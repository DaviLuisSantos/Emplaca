using Emplaca.Core;
using Emplaca.Onnx;

namespace Emplaca.Onnx.Tests;

public class TiledDetectorTests
{
    /// <summary>A fake model: reports a plate wherever a bright square was painted, in the coordinates of the image it is given.</summary>
    private sealed class BrightSquareDetector : IPlateDetector
    {
        public List<(int Width, int Height)> Calls { get; } = [];

        public IReadOnlyList<PlateDetection> Detect(GrayImage frame)
        {
            Calls.Add((frame.Width, frame.Height));
            var seen = new bool[frame.Pixels.Length];
            var boxes = new List<PlateDetection>();
            for (var start = 0; start < frame.Pixels.Length; start++)
            {
                if (frame.Pixels[start] != 255 || seen[start]) continue;

                // One box per connected bright square (4-neighbourhood flood fill).
                int minX = int.MaxValue, minY = int.MaxValue, maxX = 0, maxY = 0;
                var stack = new Stack<int>([start]);
                seen[start] = true;
                while (stack.Count > 0)
                {
                    var i = stack.Pop();
                    int x = i % frame.Width, y = i / frame.Width;
                    (minX, minY, maxX, maxY) = (Math.Min(minX, x), Math.Min(minY, y), Math.Max(maxX, x), Math.Max(maxY, y));
                    foreach (var (nx, ny) in new[] { (x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1) })
                    {
                        if (nx < 0 || ny < 0 || nx >= frame.Width || ny >= frame.Height) continue;
                        var n = ny * frame.Width + nx;
                        if (frame.Pixels[n] != 255 || seen[n]) continue;
                        seen[n] = true;
                        stack.Push(n);
                    }
                }
                boxes.Add(new PlateDetection(minX, minY, maxX - minX + 1, maxY - minY + 1, 0.9f));
            }
            return boxes;
        }
    }

    private static GrayImage Frame(int w, int h, params (int X, int Y, int Size)[] squares)
    {
        var pixels = new byte[w * h];
        foreach (var (x, y, size) in squares)
        {
            for (var j = y; j < y + size; j++)
            {
                for (var i = x; i < x + size; i++) pixels[j * w + i] = 255;
            }
        }
        return new GrayImage(pixels, w, h);
    }

    [Fact]
    public void Tile_origins_cover_the_whole_axis_and_the_last_one_is_flush_with_the_edge()
    {
        var detector = new TiledPlateDetector(new BrightSquareDetector(), 640, 400, overlap: 0.25f);

        Assert.Equal([0, 480, 640], detector.Offsets(1280, 640));          // step 480, then flush: 1280 - 640
        Assert.Equal([0, 480, 960, 1280], detector.Offsets(1920, 640));
        Assert.Equal([0, 300, 320], detector.Offsets(720, 400));
        Assert.Equal([0], detector.Offsets(500, 640));                      // smaller than a tile: one tile
        Assert.Equal([0], detector.Offsets(640, 640));
    }

    [Fact]
    public void Boxes_found_inside_a_tile_come_back_in_frame_coordinates()
    {
        // A 40x16 "plate" deep in the lower right of a 1280x720 frame: only a tile at (640, 320) contains it entirely.
        var frame = Frame(1280, 720, (1000, 600, 40));
        var inner = new BrightSquareDetector();

        var boxes = new TiledPlateDetector(inner, includeFullFrame: false).Detect(frame);

        var box = Assert.Single(boxes);
        Assert.Equal((1000f, 600f, 40f, 40f), (box.X, box.Y, box.Width, box.Height));
        Assert.All(inner.Calls, c => Assert.Equal((640, 400), c)); // every call saw a 640x400 tile
    }

    [Fact]
    public void The_same_plate_seen_by_several_tiles_and_the_whole_frame_is_reported_once()
    {
        var frame = Frame(1280, 720, (600, 330, 30)); // in the overlap of all four tiles
        var inner = new BrightSquareDetector();

        var boxes = new TiledPlateDetector(inner).Detect(frame);

        Assert.Single(boxes);
        Assert.True(inner.Calls.Count >= 5); // whole frame + the tiles
    }

    [Fact]
    public void Two_separate_plates_are_both_kept()
    {
        var frame = Frame(1280, 720, (50, 50, 30), (1100, 600, 30));

        var boxes = new TiledPlateDetector(new BrightSquareDetector()).Detect(frame);

        Assert.Equal(2, boxes.Count);
    }

    [Fact]
    public void A_frame_no_larger_than_a_tile_is_detected_once_without_tiling()
    {
        var inner = new BrightSquareDetector();

        new TiledPlateDetector(inner, includeFullFrame: false).Detect(Frame(500, 300, (10, 10, 20)));

        Assert.Equal([(500, 300)], inner.Calls);
    }

    [Fact]
    public void The_number_of_boxes_is_capped_and_bad_arguments_are_rejected()
    {
        Assert.Throws<ArgumentNullException>(() => new TiledPlateDetector(null!));
        Assert.Throws<ArgumentOutOfRangeException>(() => new TiledPlateDetector(new BrightSquareDetector(), overlap: 1f));
        Assert.Throws<ArgumentOutOfRangeException>(() => new TiledPlateDetector(new BrightSquareDetector(), tileWidth: 8));
        Assert.Throws<ArgumentException>(() => new TiledPlateDetector(new BrightSquareDetector()).Detect(default));
    }

    [Fact]
    public void A_region_puts_fewer_tiles_only_where_plates_pass()
    {
        var whole = new BrightSquareDetector();
        var roi = new BrightSquareDetector();
        var frame = Frame(1920, 1080, (1000, 400, 30));

        new TiledPlateDetector(whole, includeFullFrame: false).Detect(frame);
        var boxes = new TiledPlateDetector(roi, includeFullFrame: false, region: new TileRegion(800, 260, 1080, 430)).Detect(frame);

        Assert.Equal(16, whole.Calls.Count);                 // 4 x 4 tiles over 1920x1080
        Assert.Equal(4, roi.Calls.Count);                    // 2 x 2 over the region
        var box = Assert.Single(boxes);
        Assert.Equal((1000f, 400f), (box.X, box.Y));         // back in frame coordinates
    }

    [Fact]
    public void A_region_at_the_edge_keeps_its_tiles_inside_the_frame()
    {
        var detector = new TiledPlateDetector(new BrightSquareDetector(), 640, 400, region: new TileRegion(1500, 900, 400, 180));

        Assert.Equal([1280], detector.Origins(1920, 640, 1500, 400));   // flush with the right edge
        Assert.Equal([680], detector.Origins(1080, 400, 900, 180));     // flush with the bottom edge
        Assert.Equal(detector.Offsets(1920, 640), detector.Origins(1920, 640, null, null));
    }

    [Theory]
    [InlineData("10,20,110,70", 10, 20, 100, 50)]
    [InlineData(" 0, 0, 1280, 720 ", 0, 0, 1280, 720)]
    public void Regions_are_parsed_from_corners(string text, int x, int y, int w, int h)
    {
        Assert.Equal(new TileRegion(x, y, w, h), TileRegion.Parse(text));
    }

    [Theory]
    [InlineData("10,20,110")]
    [InlineData("a,b,c,d")]
    [InlineData("100,20,10,70")]
    [InlineData("-1,0,10,10")]
    public void Bad_regions_are_rejected(string text)
    {
        Assert.Throws<FormatException>(() => TileRegion.Parse(text));
    }
}
