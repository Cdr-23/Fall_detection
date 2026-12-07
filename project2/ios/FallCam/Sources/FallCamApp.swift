import AVFoundation
import SwiftUI

@main
struct FallCamApp: App {
    var body: some Scene {
        WindowGroup { ContentView() }
    }
}

struct ContentView: View {
    @StateObject private var streamer = Streamer()
    @AppStorage("serverAddress") private var address = "MacBook-Pro-11.local:8765"
    @AppStorage("micGain") private var micGain = 4.0

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            VStack(spacing: 18) {
                HStack(spacing: 10) {
                    Circle().fill(streamer.statusColor).frame(width: 16, height: 16)
                    Text(streamer.status).font(.title2.weight(.semibold)).foregroundStyle(.white)
                }
                CameraPreview(session: streamer.session)
                    .frame(maxWidth: 360, maxHeight: 220)
                    .clipShape(RoundedRectangle(cornerRadius: 12))
                    .opacity(streamer.running ? 1 : 0.3)
                if !streamer.running {
                    TextField("Mac address, e.g. 172.20.10.2:8765", text: $address)
                        .textFieldStyle(.roundedBorder)
                        .keyboardType(.numbersAndPunctuation)
                        .autocorrectionDisabled()
                        .textInputAutocapitalization(.never)
                        .frame(maxWidth: 360)
                }
                HStack(spacing: 10) {
                    Text("Mic boost").foregroundStyle(.white)
                    Picker("Mic boost", selection: $micGain) {
                        Text("×1").tag(1.0); Text("×2").tag(2.0); Text("×4").tag(4.0); Text("×8").tag(8.0)
                    }
                    .pickerStyle(.segmented)
                    .frame(maxWidth: 240)
                    .onChange(of: micGain) { _, g in streamer.micGain = Float(g) }
                }
                Button(streamer.running ? "Stop" : "Start") {
                    if streamer.running { streamer.stop() } else { streamer.start(address: address) }
                }
                .font(.title2.weight(.bold))
                .padding(.horizontal, 44).padding(.vertical, 16)
                .background(.white).foregroundStyle(.black)
                .clipShape(Capsule())
                Text("Whole body in view. Keep the app open.")
                    .font(.footnote).foregroundStyle(.gray)
            }
            .padding()
        }
        .onAppear {
            UIApplication.shared.isIdleTimerDisabled = true
            streamer.micGain = Float(micGain)
        }
    }
}

struct CameraPreview: UIViewRepresentable {
    let session: AVCaptureSession

    final class PreviewView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
    }

    func makeUIView(context: Context) -> PreviewView {
        let v = PreviewView()
        v.previewLayer.session = session
        v.previewLayer.videoGravity = .resizeAspect
        return v
    }

    func updateUIView(_ uiView: PreviewView, context: Context) {}
}
