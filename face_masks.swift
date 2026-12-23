// Finds faces and cuts people out of their background with macOS's own Vision framework, all on
// this Mac. Writes one person mask per photo, plus faces.json with where each face and jaw is.
// Run by cut_faces.py: face_masks <photo folder> <output folder>
import AppKit
import Vision

let photos = URL(fileURLWithPath: CommandLine.arguments[1])
let out = URL(fileURLWithPath: CommandLine.arguments[2])
let context = CIContext()
var found: [String: Any] = [:]

for file in try FileManager.default.contentsOfDirectory(at: photos, includingPropertiesForKeys: nil)
    where ["jpg", "jpeg", "png"].contains(file.pathExtension.lowercased()) {
    guard let photo = CIImage(contentsOf: file, options: [.applyOrientationProperty: true]) else { continue }
    let size = photo.extent.size
    let faces = VNDetectFaceLandmarksRequest()
    let people = VNGeneratePersonInstanceMaskRequest()
    let everyone = VNGeneratePersonSegmentationRequest()
    everyone.qualityLevel = .accurate
    everyone.outputPixelFormat = kCVPixelFormatType_OneComponent8
    let handler = VNImageRequestHandler(ciImage: photo)
    do { try handler.perform([faces, everyone]) } catch { print("failed", file.lastPathComponent, error); continue }
    try? handler.perform([people])

    let name = file.deletingPathExtension().lastPathComponent
    func save(_ buffer: CVPixelBuffer, _ suffix: String) throws {
        let mask = CIImage(cvPixelBuffer: buffer)
        let fit = mask.transformed(by: CGAffineTransform(scaleX: size.width / mask.extent.width, y: size.height / mask.extent.height))
        try context.writePNGRepresentation(of: fit, to: out.appendingPathComponent(name + suffix + ".png"), format: .L8, colorSpace: CGColorSpace(name: CGColorSpace.linearGray)!)
    }
    if let mask = everyone.results?.first { try save(mask.pixelBuffer, ".all") }
    var count = 0
    if let person = people.results?.first {
        for i in person.allInstances {
            count += 1
            try save(try person.generateScaledMaskForImage(forInstances: IndexSet(integer: i), from: handler), ".\(count)")
        }
    }
    // Vision counts y from the bottom, so flip it: everything below is in pixels from the top left.
    func points(_ region: VNFaceLandmarkRegion2D?) -> [[Double]] {
        (region?.pointsInImage(imageSize: size) ?? []).map { [Double($0.x), Double(size.height - $0.y)] }
    }
    found[name] = ["file": file.lastPathComponent, "size": [size.width, size.height], "people": count,
        "faces": (faces.results ?? []).map { f -> [String: Any] in
            let b = f.boundingBox
            return ["box": [b.minX * size.width, (1 - b.maxY) * size.height, b.width * size.width, b.height * size.height],
                    "sure": f.confidence, "roll": f.roll?.doubleValue ?? 0, "yaw": f.yaw?.doubleValue ?? 0,
                    "jaw": points(f.landmarks?.faceContour), "leftEye": points(f.landmarks?.leftEye), "rightEye": points(f.landmarks?.rightEye)]
        }] as [String: Any]
}
try JSONSerialization.data(withJSONObject: found).write(to: out.appendingPathComponent("faces.json"))
print("\(found.count) photos read")
