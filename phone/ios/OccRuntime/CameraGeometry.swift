// Turning an arbitrary phone camera into the camera the model was trained on.
// The model saw one kind of view: nuScenes CAM_FRONT, level, 1.53 m above the road, focal length 633 px at 800 px wide.
// Each phone frame is re-projected (a rotation-only homography) into such a virtual camera: gravity removes pitch and
// roll, the focal length is matched, and "forward" is wherever the phone's camera points horizontally.
import Foundation
import simd

enum VirtualCamera {
    // intrinsics of the 800x448 network input (nuScenes rig n015: cy 245.8 minus the 2 cropped rows)
    static let fx = 633.2, fy = 633.2, cx = 408.1, cy = 243.8
    static let forwardOfLidar = 0.75          // camera position along the lidar frame's y axis, metres
    static let lidarHeight = 1.84             // the model's voxel grid has the road at z = -1.84
    static let trainingHeight = 1.53

    /// Row-major 4x4, lidar frame -> network-input pixels, for a level forward-looking camera `height` above the road.
    static func projection(height: Double) -> [Double] {
        let camZ = height - lidarHeight, camY = forwardOfLidar
        // rotation lidar -> camera has rows right (1,0,0), down (0,0,-1), forward (0,1,0)
        return [fx, cx, 0, -cx * camY,
                0, cy, -fy, fy * camZ - cy * camY,
                0, 1, 0, -camY,
                0, 0, 0, 1]
    }

    /// For a recorded video from a level camera with an assumed horizontal field of view and horizon row: maps a
    /// network-input pixel to source pixels (matching the focal length, the image centre column and the horizon).
    static func homography(width: Int, height: Int, hfovDegrees: Double, horizon: Double) -> simd_float3x3 {
        let sourceFocal = Double(width) / 2 / tan(hfovDegrees * .pi / 360)
        let sx = sourceFocal / fx, sy = sourceFocal / fy
        return simd_float3x3(rows: [SIMD3(Float(sx), 0, Float(Double(width) / 2 - sx * cx)),
                                    SIMD3(0, Float(sy), Float(horizon * Double(height) - sy * cy)),
                                    SIMD3(0, 0, 1)])
    }
}

struct PhoneIntrinsics {
    var fx: Float, fy: Float, cx: Float, cy: Float
    var width: Int, height: Int
}

struct Leveling {
    /// Columns: the virtual camera's right, down and forward axes in the phone camera's frame (x right, y down, z ahead).
    var axes: simd_float3x3
    var pitchDownDegrees: Float
    var rollDegrees: Float

    /// `gravity`: CMDeviceMotion gravity in the device frame. The back camera's native image has right = device -y,
    /// down = device -x, forward = device -z (landscape with the top of the phone to the left is upright).
    init(deviceGravity g: SIMD3<Float>) {
        var down = SIMD3<Float>(-g.y, -g.x, -g.z)
        down = simd_length(down) > 1e-3 ? simd_normalize(down) : SIMD3(0, 1, 0)
        var forward = SIMD3<Float>(0, 0, 1) - down * down.z
        forward = simd_length(forward) > 0.2 ? simd_normalize(forward) : SIMD3(0, 0, 1)   // pointing at the floor or sky
        let right = simd_normalize(simd_cross(down, forward))
        axes = simd_float3x3(columns: (right, simd_cross(forward, right), forward))
        pitchDownDegrees = asin(max(-1, min(1, down.z))) * 180 / .pi
        rollDegrees = atan2(down.x, down.y) * 180 / .pi
    }

    /// Maps a network-input pixel (u, v, 1) to homogeneous phone-image pixel coordinates.
    func homography(_ k: PhoneIntrinsics) -> simd_float3x3 {
        let kPhone = simd_float3x3(rows: [SIMD3(k.fx, 0, k.cx), SIMD3(0, k.fy, k.cy), SIMD3(0, 0, 1)])
        let kVirtualInverse = simd_float3x3(rows: [
            SIMD3(Float(1 / VirtualCamera.fx), 0, Float(-VirtualCamera.cx / VirtualCamera.fx)),
            SIMD3(0, Float(1 / VirtualCamera.fy), Float(-VirtualCamera.cy / VirtualCamera.fy)),
            SIMD3(0, 0, 1)])
        return kPhone * axes * kVirtualInverse
    }

    /// Share of the network input that the phone image actually covers (the rest is filled with neutral grey).
    func coverage(_ k: PhoneIntrinsics) -> Float {
        let h = homography(k)
        var inside = 0, total = 0
        for v in stride(from: 4, to: 448, by: 8) {
            for u in stride(from: 4, to: 800, by: 8) {
                let p = h * SIMD3<Float>(Float(u), Float(v), 1)
                total += 1
                if p.z > 0 {
                    let x = p.x / p.z, y = p.y / p.z
                    if x >= 0 && y >= 0 && x <= Float(k.width - 1) && y <= Float(k.height - 1) { inside += 1 }
                }
            }
        }
        return Float(inside) / Float(total)
    }
}
