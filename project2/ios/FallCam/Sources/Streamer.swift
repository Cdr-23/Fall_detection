import AVFoundation
import CoreImage
import SwiftUI
import UIKit

/// Streams the back camera (JPEG, ~15 images/s) and the microphone (16 kHz mono int16) to the
/// Mac over a plain local WebSocket, and plays the WAV the Mac sends back. Same protocol as the
/// web page (project2/fallagent/server.py):
///   phone -> Mac  [1][float64 LE timestamp][JPEG]   [2][int16 PCM]   text {"type":"played"|"hello"}
///   Mac -> phone  [3][WAV]
/// The microphone is muted while the phone speaks, so the system never hears its own question.
final class Streamer: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate, AVAudioPlayerDelegate {
    @Published var status = "Not started"
    @Published var statusColor = Color.gray
    @Published var running = false
    /// Digital microphone gain (the .default audio mode has no automatic gain control).
    var micGain: Float = 4.0

    let session = AVCaptureSession()
    private let videoQueue = DispatchQueue(label: "video")
    private let ciContext = CIContext()
    private var socket: URLSessionWebSocketTask?
    private var url: URL?
    private var lastFrame = 0.0
    private var pendingFrames = 0
    private let fps = 15.0

    private let engine = AVAudioEngine()
    private var converter: AVAudioConverter?
    private let pcmFormat = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16000, channels: 1, interleaved: true)!
    private var player: AVAudioPlayer?
    private var playing = false
    private var rotation: AVCaptureDevice.RotationCoordinator?
    private var rotationObservation: NSKeyValueObservation?

    // MARK: start / stop

    func start(address: String) {
        let host = address.trimmingCharacters(in: .whitespaces)
        guard let u = URL(string: "ws://\(host)/ws/phone") else { setStatus("Bad address", .red); return }
        url = u
        running = true
        setStatus("Starting…", .orange)
        AVCaptureDevice.requestAccess(for: .video) { videoOK in
            AVAudioApplication.requestRecordPermission { audioOK in
                DispatchQueue.main.async {
                    guard videoOK, audioOK else {
                        self.setStatus("Allow camera and microphone in Settings", .red)
                        self.running = false
                        return
                    }
                    self.configureAudio()
                    self.configureCamera()
                    self.connect()
                }
            }
        }
    }

    func stop() {
        running = false
        socket?.cancel(with: .goingAway, reason: nil)
        socket = nil
        videoQueue.async { self.session.stopRunning() }
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        setStatus("Stopped", .gray)
    }

    private func setStatus(_ text: String, _ color: Color) {
        DispatchQueue.main.async { self.status = text; self.statusColor = color }
    }

    // MARK: WebSocket

    private func connect() {
        guard running, let url else { return }
        let task = URLSession.shared.webSocketTask(with: url)
        task.maximumMessageSize = 16 * 1024 * 1024
        socket = task
        task.resume()
        task.send(.string("{\"type\":\"hello\"}")) { [weak self] err in
            if err == nil { self?.setStatus("Watching", .green) }
        }
        receive(task)
    }

    private func receive(_ task: URLSessionWebSocketTask) {
        task.receive { [weak self] result in
            guard let self else { return }
            switch result {
            case .failure:
                guard self.running else { return }
                self.setStatus("Reconnecting…", .orange)
                DispatchQueue.main.asyncAfter(deadline: .now() + 1) { if self.socket === task { self.connect() } }
            case .success(let message):
                switch message {
                case .data(let d) where d.first == 3:
                    self.play(d.dropFirst())
                case .string(let s):
                    if s.contains("\"state\"") {
                        let alert = !s.contains("MONITORING") && !s.contains("CLOSED")
                        self.setStatus(alert ? "Alert in progress" : "Watching", alert ? .red : .green)
                    }
                default: break
                }
                self.receive(task)
            }
        }
    }

    private func send(_ data: Data, isFrame: Bool = false) {
        guard let socket else { return }
        if isFrame { pendingFrames += 1 }
        socket.send(.data(data)) { [weak self] _ in
            if isFrame { self?.videoQueue.async { self?.pendingFrames -= 1 } }
        }
    }

    // MARK: camera

    private func configureCamera() {
        videoQueue.async {
            guard self.session.inputs.isEmpty else { self.session.startRunning(); return }
            self.session.beginConfiguration()
            self.session.sessionPreset = .vga640x480
            guard let cam = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
                  let input = try? AVCaptureDeviceInput(device: cam), self.session.canAddInput(input) else {
                self.setStatus("No camera", .red); return
            }
            self.session.addInput(input)
            let output = AVCaptureVideoDataOutput()
            output.alwaysDiscardsLateVideoFrames = true
            output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
            output.setSampleBufferDelegate(self, queue: self.videoQueue)
            if self.session.canAddOutput(output) { self.session.addOutput(output) }
            self.session.commitConfiguration()
            // keep the image upright whatever the phone's orientation
            let coordinator = AVCaptureDevice.RotationCoordinator(device: cam, previewLayer: nil)
            self.rotation = coordinator
            let apply = { [weak output] in
                if let c = output?.connection(with: .video) {
                    let a = coordinator.videoRotationAngleForHorizonLevelCapture
                    if c.isVideoRotationAngleSupported(a) { c.videoRotationAngle = a }
                }
            }
            apply()
            self.rotationObservation = coordinator.observe(\.videoRotationAngleForHorizonLevelCapture) { _, _ in
                self.videoQueue.async { apply() }
            }
            self.session.startRunning()
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        let t = CMSampleBufferGetPresentationTimeStamp(sampleBuffer).seconds
        guard running, t - lastFrame >= 1.0 / fps - 0.005, pendingFrames < 3,
              let pixels = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        lastFrame = t
        let image = CIImage(cvPixelBuffer: pixels)
        guard let space = CGColorSpace(name: CGColorSpace.sRGB),
              let jpeg = ciContext.jpegRepresentation(of: image, colorSpace: space,
                  options: [kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: 0.7]) else { return }
        var msg = Data([1])
        var ts = t.bitPattern.littleEndian
        msg.append(Data(bytes: &ts, count: 8))
        msg.append(jpeg)
        send(msg, isFrame: true)
    }

    // MARK: microphone and speaker

    private func configureAudio() {
        let s = AVAudioSession.sharedInstance()
        // .default mode (not .voiceChat, which lowers the volume and can route to the earpiece);
        // the microphone is muted while the phone speaks, so there is no echo to cancel.
        try? s.setCategory(.playAndRecord, mode: .default, options: [.defaultToSpeaker, .allowBluetoothA2DP])
        try? s.setActive(true)
        try? s.overrideOutputAudioPort(.speaker)
        if s.isInputGainSettable { try? s.setInputGain(1.0) }       // hardware gain at maximum
        let input = engine.inputNode
        let inFormat = input.outputFormat(forBus: 0)
        converter = AVAudioConverter(from: inFormat, to: pcmFormat)
        input.removeTap(onBus: 0)
        input.installTap(onBus: 0, bufferSize: 4096, format: inFormat) { [weak self] buffer, _ in
            self?.handleMic(buffer)
        }
        try? engine.start()
    }

    private func handleMic(_ buffer: AVAudioPCMBuffer) {
        guard running, !playing, let converter else { return }
        let ratio = pcmFormat.sampleRate / buffer.format.sampleRate
        let capacity = AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 32
        guard let out = AVAudioPCMBuffer(pcmFormat: pcmFormat, frameCapacity: capacity) else { return }
        var used = false
        var error: NSError?
        converter.convert(to: out, error: &error) { _, status in
            if used { status.pointee = .noDataNow; return nil }
            used = true
            status.pointee = .haveData
            return buffer
        }
        guard error == nil, out.frameLength > 0, let ch = out.int16ChannelData else { return }
        let n = Int(out.frameLength)
        if micGain != 1 {
            for i in 0..<n {
                let v = Float(ch[0][i]) * micGain
                ch[0][i] = Int16(max(-32768, min(32767, v)))
            }
        }
        var msg = Data([2])
        msg.append(UnsafeBufferPointer(start: ch[0], count: Int(out.frameLength)))
        send(msg)
    }

    private func play(_ wav: Data) {
        DispatchQueue.main.async {
            do {
                self.playing = true
                try? AVAudioSession.sharedInstance().overrideOutputAudioPort(.speaker)
                let p = try AVAudioPlayer(data: wav)
                p.delegate = self
                p.volume = 1.0
                self.player = p
                p.play()
            } catch {
                self.finished()
            }
        }
    }

    func audioPlayerDidFinishPlaying(_ player: AVAudioPlayer, successfully flag: Bool) { finished() }

    private func finished() {
        playing = false
        socket?.send(.string("{\"type\":\"played\"}")) { _ in }
    }
}
