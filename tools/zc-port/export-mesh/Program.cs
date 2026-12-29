// MIT License (LICENSE beside this file): built into one program with CUE4Parse (Apache-2.0), which the GPL-2.0 of the
// rest of this repository would not allow. It runs on its own; the scripts only start it.
using CUE4Parse.FileProvider;
using CUE4Parse.MappingsProvider;
using CUE4Parse.UE4.Assets;
using CUE4Parse.UE4.Assets.Exports;
using CUE4Parse.UE4.Assets.Exports.SkeletalMesh;
using CUE4Parse.UE4.Assets.Objects;
using CUE4Parse.UE4.Assets.Readers;
using CUE4Parse.UE4.Objects.UObject;
using CUE4Parse.UE4.Readers;
using CUE4Parse.UE4.Versions;

// Usage: export-mesh <out dir> <mesh.uasset>...
// Writes <out dir>/<mesh name>.mesh with the reference skeleton, material slots, and every LOD.
if (args.Length < 2)
{
    Console.Error.WriteLine("usage: export-mesh <out dir> <mesh.uasset>...");
    return 1;
}
var outDir = Path.GetFullPath(args[0]);
var inputs = args.Skip(1).ToArray();
Directory.CreateDirectory(outDir);

foreach (var input in inputs)
{
    var file = File.ReadAllBytes(input);
    var names = ReadNames(file);
    var headerSize = BitConverter.ToInt32(file, 4);
    var body = file.AsSpan(headerSize).ToArray();
    var stem = Path.GetFileNameWithoutExtension(input);
    var (bonesAt, bones) = FindSkeleton(body, names);
    var cursor = bonesAt + 4 + bones.Count * 12;
    var poseCount = BitConverter.ToInt32(body, cursor);
    if (poseCount != bones.Count) throw new InvalidDataException($"{stem}: pose count {poseCount} != {bones.Count}");
    cursor += 4;
    var poses = new double[bones.Count][];
    for (var i = 0; i < bones.Count; i++)
    {
        poses[i] = new double[10];
        for (var j = 0; j < 10; j++) poses[i][j] = BitConverter.ToDouble(body, cursor + (i * 10 + j) * 8);
    }
    cursor += bones.Count * 80;
    var mapCount = BitConverter.ToInt32(body, cursor);
    if (mapCount != bones.Count) throw new InvalidDataException($"{stem}: name map count {mapCount}");
    cursor += 4 + mapCount * 12;

    var slots = FindMaterialSlots(body, names, bonesAt);
    var materials = slots.Select(s => s.Name).ToArray();
    var lods = ReadLods(body, new LocalPackage(names, stem), cursor);
    Console.WriteLine($"{stem}: bones {bones.Count} lods {lods.Count} materials [{string.Join(", ", slots.Select(s => $"{s.Name}@{s.Import}"))}]");

    using var bin = new BinaryWriter(File.Create(Path.Combine(outDir, stem + ".mesh")));
    bin.Write(0x3248534D);
    bin.Write(bones.Count);
    for (var i = 0; i < bones.Count; i++)
    {
        bin.Write(bones[i].Name);
        bin.Write(bones[i].Parent);
        foreach (var value in poses[i]) bin.Write(value);
    }
    bin.Write(materials.Length);
    foreach (var material in materials) bin.Write(material);
    foreach (var slot in slots) bin.Write(slot.Import);
    bin.Write(lods.Count);
    foreach (var lod in lods)
    {
        var verts = lod.VertexBufferGPUSkin?.VertsFloat ?? [];
        var indices = lod.Indices?.Buffer ?? [];
        bin.Write(verts.Length);
        bin.Write(indices.Length);
        bin.Write(lod.Sections.Length);
        foreach (var section in lod.Sections)
        {
            bin.Write((int)section.MaterialIndex);
            bin.Write(section.BaseIndex);
            bin.Write(section.NumTriangles);
            bin.Write((int)section.BaseVertexIndex);
            bin.Write(section.NumVertices);
            bin.Write(section.BoneMap.Length);
            foreach (var bone in section.BoneMap) bin.Write((int)bone);
        }
        foreach (var vert in verts)
        {
            bin.Write(vert.Pos.X);
            bin.Write(vert.Pos.Y);
            bin.Write(vert.Pos.Z);
            var normal = vert.Normal.Length > 2 ? vert.Normal[2] : default;
            bin.Write(normal.X);
            bin.Write(normal.Y);
            bin.Write(normal.Z);
            var uv = vert.UVs.Length > 0 ? vert.UVs[0] : default;
            bin.Write(uv.U);
            bin.Write(uv.V);
            var inf = vert.Infs;
            var count = inf?.BoneIndex.Length ?? 0;
            bin.Write(count);
            bin.Write(inf?.bUse16BitBoneWeight ?? false);
            for (var i = 0; i < count; i++)
            {
                bin.Write(inf!.BoneIndex[i]);
                bin.Write(inf.BoneWeight[i]);
            }
        }
        foreach (var index in indices) bin.Write((int)index);
        Console.WriteLine($"  lod verts {verts.Length} tris {indices.Length / 3} sections {lod.Sections.Length} " +
                          string.Join(" ", lod.Sections.Select(s => $"[mat {s.MaterialIndex} v {s.NumVertices} t {s.NumTriangles} b {s.BoneMap.Length}]")));
    }
}
return 0;

// FSkeletalMaterial array sits right before the reference skeleton:
// int count, then per slot: FPackageIndex, FName slot, bool hasImported (+FName), UV info (24 bytes), overlay FPackageIndex.
static List<(string Name, int Import)> FindMaterialSlots(byte[] blob, FNameEntrySerialized[] names, int bonesAt)
{
    for (var count = 1; count <= 32; count++)
    {
        foreach (var imported in new[] { false, true })
        {
            var size = 44 + (imported ? 8 : 0);
            var start = bonesAt - count * size - 4;
            if (start < 0 || BitConverter.ToInt32(blob, start) != count) continue;
            var slots = new List<(string, int)>();
            for (var i = 0; i < count; i++)
            {
                var at = start + 4 + i * size;
                var import = BitConverter.ToInt32(blob, at);
                var nameIndex = BitConverter.ToInt32(blob, at + 4);
                var number = BitConverter.ToInt32(blob, at + 8);
                var flag = BitConverter.ToInt32(blob, at + 12);
                if (nameIndex < 0 || nameIndex >= names.Length || number is < 0 or > 64 || flag != (imported ? 1 : 0)) break;
                var name = number == 0 ? names[nameIndex].Name! : $"{names[nameIndex].Name}_{number - 1}";
                slots.Add((name, import));
            }
            if (slots.Count == count) return slots;
        }
    }
    throw new InvalidDataException("material slot table not found before skeleton");
}

static (int, List<(string Name, int Parent)>) FindSkeleton(byte[] blob, FNameEntrySerialized[] names)
{
    // Part meshes can carry a reduced skeleton (boots: root, pelvis, legs only).
    string[] keywords = ["pelvis", "spine", "head", "clavicle", "thigh", "hand", "root", "neck", "calf", "foot", "upperarm", "lowerarm"];
    for (var off = 0; off + 400 < blob.Length; off++)
    {
        var count = BitConverter.ToInt32(blob, off);
        // Cloth-heavy outfits (Mandalorian Man001A) carry 600+ bones.
        if (count is < 4 or > 4000 || off + 4 + count * 12 > blob.Length) continue;
        var bones = new List<(string, int)>();
        var ok = true;
        for (var i = 0; i < count && ok; i++)
        {
            var nameIndex = BitConverter.ToInt32(blob, off + 4 + i * 12);
            var number = BitConverter.ToInt32(blob, off + 8 + i * 12);
            var parent = BitConverter.ToInt32(blob, off + 12 + i * 12);
            ok = nameIndex >= 0 && nameIndex < names.Length && number is >= 0 and <= 32 &&
                 (i == 0 ? parent == -1 : parent >= -1 && parent < i);
            if (ok) bones.Add((number == 0 ? names[nameIndex].Name! : $"{names[nameIndex].Name}_{number - 1}", parent));
        }
        if (!ok) continue;
        var text = string.Join(" ", bones.Select(b => b.Item1.ToLowerInvariant()));
        if (keywords.Count(text.Contains) < 3) continue;
        // The pose array (same count) must follow the bone and name arrays.
        if (off + 8 + count * 12 > blob.Length || BitConverter.ToInt32(blob, off + 4 + count * 12) != count) continue;
        return (off, bones);
    }
    throw new InvalidDataException("no reference skeleton found");
}

static List<FStaticLODModel> ReadLods(byte[] body, LocalPackage package, int cookedOffset)
{
    Exception? last = null;
    foreach (var vertexColors in new[] { false, true })
    {
        foreach (var keepMobile in new[] { false, true })
        {
            try
            {
                return ReadLodsWith(body, package, cookedOffset, keepMobile, vertexColors);
            }
            catch (Exception ex)
            {
                Console.WriteLine($"  {package.Name} keepMobile {keepMobile} colors {vertexColors}: {ex.GetType().Name} {ex.Message}");
                last = ex;
            }
        }
    }
    throw last!;
}

static List<FStaticLODModel> ReadLodsWith(byte[] body, LocalPackage package, int cookedOffset, bool keepMobile, bool vertexColors)
{
    var versions = new VersionContainer(
        EGame.GAME_UE5_6,
        optionOverrides: new Dictionary<string, bool> { ["SkeletalMesh.KeepMobileMinLODSettingOnDesktop"] = keepMobile });
    var archive = new FAssetArchive(new FByteArchive(package.Name, body, versions), package);
    archive.Position = cookedOffset;
    if (!archive.ReadBoolean()) throw new InvalidDataException("mesh is not cooked");
    if (keepMobile) _ = archive.Read<int>();
    var count = archive.Read<int>();
    if (count is < 1 or > 8) throw new InvalidDataException($"lod count {count}");
    var lods = new List<FStaticLODModel>();
    for (var i = 0; i < count; i++)
    {
        var lod = new FStaticLODModel();
        lod.SerializeRenderItem(archive, vertexColors);
        var verts = lod.VertexBufferGPUSkin?.VertsFloat ?? [];
        if (verts.Length == 0) throw new InvalidDataException($"lod {i} has no float vertices");
        lods.Add(lod);
    }
    return lods;
}

static FNameEntrySerialized[] ReadNames(byte[] data)
{
    const int start = 60;
    var num = BitConverter.ToInt32(data, start);
    var headerAt = start + 16 + num * 8;
    var cursor = headerAt + num * 2;
    var names = new FNameEntrySerialized[num];
    for (var i = 0; i < num; i++)
    {
        var length = ((data[headerAt + i * 2] & 0x7F) << 8) + data[headerAt + i * 2 + 1];
        names[i] = new FNameEntrySerialized(System.Text.Encoding.ASCII.GetString(data, cursor, length));
        cursor += length;
    }
    return names;
}

sealed class LocalPackage : IPackage
{
    public LocalPackage(FNameEntrySerialized[] names, string name)
    {
        NameMap = names;
        Name = name;
        Summary.PackageFlags = (EPackageFlags)0x80002200;
    }

    public string Name { get; set; }
    public IFileProvider? Provider => null;
    public string? ArchiveName => Name;
    public TypeMappings? Mappings => null;
    public FPackageFileSummary Summary { get; } = new();
    public FNameEntrySerialized[] NameMap { get; }
    public int ImportMapLength => 0;
    public int ExportMapLength => 1;
    public Lazy<UObject>[] ExportsLazy => [];
    public bool IsFullyLoaded => true;
    public bool CanDeserialize => false;
    public bool HasFlags(EPackageFlags flags) => (Summary.PackageFlags & flags) != 0;
    public int GetExportIndex(string name, StringComparison comparisonType = StringComparison.Ordinal) => -1;
    public ResolvedObject? ResolvePackageIndex(FPackageIndex? index) => null;
}
