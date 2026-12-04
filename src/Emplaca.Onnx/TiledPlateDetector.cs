using System.Globalization;
using Emplaca.Core;

namespace Emplaca.Onnx;

/// <summary>
/// Finds small plates by looking at the frame in tiles. <see cref="OnnxPlateDetector"/> shrinks whatever it is given to 512x320, so
/// in a 1280x720 frame (scale 0.4) a plate under ~90 px wide ends up below the smallest size it learned to see, and in a 1920x1080
/// frame (scale 0.27) under ~135 px. Cutting the frame into overlapping tiles of 640x400 makes each tile reach the model at scale
/// 0.8, where a 45 px plate is as large as the model's smallest training plates. The detections of the whole frame and of every tile
/// are merged in frame coordinates with non-maximum suppression.
/// </summary>
/// <remarks>Cost: one extra model run per tile (9 for 1280x720, 16 for 1920x1080, 36 for 2880x1620). A camera sees plates only where
/// the road is, so a <see cref="TileRegion"/> restricts the tiles to that part of the frame (the whole-frame pass still runs). The
/// wrapped detector is not disposed here.</remarks>
public sealed class TiledPlateDetector : IPlateDetector
{
    private readonly IPlateDetector _inner;
    private readonly int _tileWidth;
    private readonly int _tileHeight;
    private readonly float _overlap;
    private readonly bool _includeFullFrame;
    private readonly int _maxDetections;
    private readonly TileRegion? _region;

    /// <param name="inner">Detector run on every tile (and on the whole frame).</param>
    /// <param name="tileWidth">Tile width in frame pixels. Together with the height it should have the model's 1.6 aspect ratio.</param>
    /// <param name="tileHeight">Tile height in frame pixels.</param>
    /// <param name="overlap">Fraction of a tile shared with its neighbour, so a plate cut by one tile border is whole in the next.</param>
    /// <param name="includeFullFrame">Also run on the whole frame, which keeps finding the large plates the tiles may cut.</param>
    /// <param name="maxDetections">Upper bound of boxes returned.</param>
    /// <param name="region">Part of the frame where plates can appear (the road); tiles only cover it. Null: the whole frame.</param>
    public TiledPlateDetector(IPlateDetector inner, int tileWidth = 640, int tileHeight = 400, float overlap = 0.25f,
        bool includeFullFrame = true, int maxDetections = 16, TileRegion? region = null)
    {
        _inner = inner ?? throw new ArgumentNullException(nameof(inner));
        ArgumentOutOfRangeException.ThrowIfLessThan(tileWidth, 32);
        ArgumentOutOfRangeException.ThrowIfLessThan(tileHeight, 32);
        ArgumentOutOfRangeException.ThrowIfNegative(overlap);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(overlap, 1f);
        ArgumentOutOfRangeException.ThrowIfLessThan(maxDetections, 1);
        if (region is { } r && (r.Width < 1 || r.Height < 1)) throw new ArgumentOutOfRangeException(nameof(region), "The region must not be empty.");
        (_tileWidth, _tileHeight, _overlap, _includeFullFrame, _maxDetections, _region) =
            (tileWidth, tileHeight, overlap, includeFullFrame, maxDetections, region);
    }

    /// <inheritdoc />
    public IReadOnlyList<PlateDetection> Detect(GrayImage frame)
    {
        if (frame.IsEmpty) throw new ArgumentException("Frame is empty.", nameof(frame));

        var found = new List<PlateDetection>();
        var tiled = frame.Width > _tileWidth || frame.Height > _tileHeight;
        if (_includeFullFrame || !tiled) found.AddRange(_inner.Detect(frame));

        if (tiled)
        {
            var width = Math.Min(_tileWidth, frame.Width);
            var height = Math.Min(_tileHeight, frame.Height);
            foreach (var y in Origins(frame.Height, height, _region?.Y, _region?.Height))
            {
                foreach (var x in Origins(frame.Width, width, _region?.X, _region?.Width))
                {
                    if (!frame.TryCrop(new PlateDetection(x, y, width, height, 1f), 0f, out var tile)) continue;
                    foreach (var d in _inner.Detect(tile)) found.Add(d with { X = d.X + x, Y = d.Y + y });
                }
            }
        }
        return OnnxPlateDetector.NonMaxSuppression(found, _maxDetections);
    }

    /// <summary>Tile origins along one axis over the region (or the whole frame), each kept inside the frame.</summary>
    internal IReadOnlyList<int> Origins(int frameSize, int tileSize, int? regionStart, int? regionSize)
    {
        if (regionStart is null || regionSize is null) return Offsets(frameSize, tileSize);
        var start = Math.Clamp(regionStart.Value, 0, frameSize - 1);
        var end = Math.Clamp(regionStart.Value + regionSize.Value, start + 1, frameSize);
        return Offsets(end - start, tileSize).Select(o => Math.Clamp(start + o, 0, frameSize - tileSize)).Distinct().ToList();
    }

    /// <summary>Tile origins along one axis: evenly stepped, the last one flush with the edge so the whole frame is covered.</summary>
    internal IReadOnlyList<int> Offsets(int frameSize, int tileSize)
    {
        if (frameSize <= tileSize) return [0];
        var step = Math.Max(1, (int)MathF.Round(tileSize * (1f - _overlap)));
        var offsets = new List<int>();
        for (var o = 0; o + tileSize < frameSize; o += step) offsets.Add(o);
        offsets.Add(frameSize - tileSize);
        return offsets;
    }
}

/// <summary>A rectangle of the frame, in pixels, where the tiles of <see cref="TiledPlateDetector"/> are placed.</summary>
public readonly record struct TileRegion(int X, int Y, int Width, int Height)
{
    /// <summary>Parses <c>"x1,y1,x2,y2"</c> (corners, frame pixels).</summary>
    public static TileRegion Parse(string text)
    {
        var parts = text.Split(',');
        var v = new int[4];
        if (parts.Length != 4 || !parts.Select((p, i) => int.TryParse(p.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out v[i])).All(ok => ok))
            throw new FormatException($"Expected x1,y1,x2,y2 in frame pixels, got '{text}'.");
        if (v[0] < 0 || v[1] < 0 || v[2] <= v[0] || v[3] <= v[1])
            throw new FormatException($"Expected 0 <= x1 < x2 and 0 <= y1 < y2, got '{text}'.");
        return new TileRegion(v[0], v[1], v[2] - v[0], v[3] - v[1]);
    }
}
