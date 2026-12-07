import UIKit

private func image(_ rgba: [UInt8], _ w: Int, _ h: Int) -> UIImage? {
    guard let provider = CGDataProvider(data: Data(rgba) as CFData),
          let cg = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4,
                           space: CGColorSpaceCreateDeviceRGB(),
                           bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                           provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent) else { return nil }
    return UIImage(cgImage: cg)
}

/// The bundled frame (BGR 800x450) as the network sees it (top 2 rows cropped).
func cameraPicture(_ raw: Data) -> UIImage? {
    let w = 800, h = 448
    var out = [UInt8](repeating: 255, count: w * h * 4)
    raw.withUnsafeBytes { p in
        let s = p.bindMemory(to: UInt8.self)
        for i in 0..<(w * h) {
            let j = (i + 2 * w) * 3
            out[i * 4] = s[j + 2]; out[i * 4 + 1] = s[j + 1]; out[i * 4 + 2] = s[j]
        }
    }
    return image(out, w, h)
}

/// SurroundOcc / nuScenes-lidarseg class colours, 1...16.
private let palette: [(UInt8, UInt8, UInt8)] = [
    (0, 0, 0), (255, 120, 50), (255, 192, 203), (255, 255, 0), (0, 150, 245), (0, 255, 255), (200, 180, 0), (255, 0, 0),
    (255, 240, 150), (135, 60, 0), (160, 32, 240), (255, 0, 255), (139, 137, 137), (75, 0, 75), (150, 240, 80),
    (230, 230, 250), (0, 175, 0), (30, 30, 30),
]

/// Top view of the predicted occupancy ahead of the car: highest occupied voxel of each column, forward = up,
/// x (right) -35...35 m, y 0...50 m.
func topPicture(argmax: [UInt8], voxels: [UInt32]) -> UIImage? {
    guard argmax.count == voxels.count, !voxels.isEmpty else { return nil }
    let x0 = 30, w = 140, y0 = 100, h = 100
    var out = [UInt8](repeating: 255, count: w * h * 4)
    for i in 0..<(w * h) { out[i * 4] = 30; out[i * 4 + 1] = 30; out[i * 4 + 2] = 34 }
    var top = [Int](repeating: -1, count: w * h)
    for (q, lin) in voxels.enumerated() {
        let c = Int(argmax[q])
        if c == 0 || c == 17 { continue }
        let x = Int(lin) / 3200 - x0, y = (Int(lin) / 16) % 200 - y0, z = Int(lin) % 16
        if x < 0 || x >= w || y < 0 || y >= h { continue }
        let p = (h - 1 - y) * w + x
        if z > top[p] {
            top[p] = z
            out[p * 4] = palette[c].0; out[p * 4 + 1] = palette[c].1; out[p * 4 + 2] = palette[c].2
        }
    }
    return image(out, w, h)
}
