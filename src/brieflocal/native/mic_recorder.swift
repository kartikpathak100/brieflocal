import Foundation
import AVFoundation

// Usage: mic_recorder <output.wav>
// Prints READY once recording, LEVEL:<dB> ~4x/sec, SAVED on clean stop.
// Stops on SIGINT/SIGTERM or when stdin receives a line / closes.

setbuf(stdout, nil)
guard CommandLine.arguments.count > 1 else {
    FileHandle.standardError.write("ERROR: missing output path\n".data(using: .utf8)!)
    exit(2)
}
let outURL = URL(fileURLWithPath: CommandLine.arguments[1])

func fail(_ msg: String) -> Never {
    FileHandle.standardError.write("ERROR: \(msg)\n".data(using: .utf8)!)
    exit(1)
}

let status = AVCaptureDevice.authorizationStatus(for: .audio)
if status == .notDetermined {
    let sem = DispatchSemaphore(value: 0)
    AVCaptureDevice.requestAccess(for: .audio) { _ in sem.signal() }
    sem.wait()
}
let finalStatus = AVCaptureDevice.authorizationStatus(for: .audio)
if finalStatus == .denied || finalStatus == .restricted {
    fail("Microphone permission denied. Enable it in System Settings > Privacy & Security > Microphone for your terminal/app.")
}
if AVCaptureDevice.default(for: .audio) == nil {
    fail("No audio input device available.")
}

let settings: [String: Any] = [
    AVFormatIDKey: Int(kAudioFormatLinearPCM),
    AVSampleRateKey: 16000.0,
    AVNumberOfChannelsKey: 1,
    AVLinearPCMBitDepthKey: 16,
    AVLinearPCMIsFloatKey: false,
    AVLinearPCMIsBigEndianKey: false,
]

let recorder: AVAudioRecorder
do {
    recorder = try AVAudioRecorder(url: outURL, settings: settings)
} catch {
    fail("Could not create recorder: \(error.localizedDescription)")
}
recorder.isMeteringEnabled = true
guard recorder.prepareToRecord(), recorder.record() else {
    fail("Recorder failed to start (microphone busy or permission missing).")
}
print("READY")

func finish() {
    recorder.stop()
    print("SAVED")
    exit(0)
}

signal(SIGINT, SIG_IGN)
signal(SIGTERM, SIG_IGN)
let sigint = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
sigint.setEventHandler { finish() }
sigint.resume()
let sigterm = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
sigterm.setEventHandler { finish() }
sigterm.resume()

let meter = DispatchSource.makeTimerSource(queue: .main)
meter.schedule(deadline: .now(), repeating: .milliseconds(250))
meter.setEventHandler {
    recorder.updateMeters()
    print("LEVEL:\(recorder.averagePower(forChannel: 0))")
}
meter.resume()

DispatchQueue.global().async {
    _ = readLine()
    DispatchQueue.main.async { finish() }
}

RunLoop.main.run()
