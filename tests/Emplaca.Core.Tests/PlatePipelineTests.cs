using Emplaca.Core;

namespace Emplaca.Core.Tests;

public class PlatePipelineTests
{
    private sealed class FakeDetector(params PlateDetection[] boxes) : IPlateDetector
    {
        public IReadOnlyList<PlateDetection> Detect(GrayImage frame) => boxes;
    }

    /// <summary>Reads the first pixel of each crop as an index into <c>plates</c>, so tests can tell which crop went where.</summary>
    private sealed class FakeRecognizer(params string[] plates) : IPlateRecognizer
    {
        public List<GrayImage> Seen { get; } = [];

        public IReadOnlyList<CharDistribution> Recognize(GrayImage plate) => RecognizeBatch([plate])[0];

        public IReadOnlyList<IReadOnlyList<CharDistribution>> RecognizeBatch(IReadOnlyList<GrayImage> crops)
        {
            Seen.AddRange(crops);
            return [.. crops.Select(c => (IReadOnlyList<CharDistribution>)
                [.. plates[c.Pixels[0]].Select(ch => CharDistribution.FromObserved(ch, ConfusionTable.Default))])];
        }
    }

    private static GrayImage Frame(int w = 100, int h = 50, Func<int, int, byte>? pixel = null)
    {
        var pixels = new byte[w * h];
        for (var y = 0; y < h; y++)
        {
            for (var x = 0; x < w; x++) pixels[y * w + x] = pixel?.Invoke(x, y) ?? 0;
        }
        return new GrayImage(pixels, w, h);
    }

    [Fact]
    public void Reads_each_detected_plate_best_first()
    {
        // Left half of the frame is pixel 0, right half pixel 1: the recognizer "reads" a different plate in each box.
        var frame = Frame(pixel: (x, _) => (byte)(x < 50 ? 0 : 1));
        var detector = new FakeDetector(
            new PlateDetection(5, 5, 20, 10, 0.6f),
            new PlateDetection(60, 5, 20, 10, 0.9f));
        var pipeline = new PlatePipeline(detector, new FakeRecognizer("ABC1D23", "XYZ9876"));

        var readings = pipeline.Process(frame);

        Assert.Equal(["XYZ9876", "ABC1D23"], readings.Select(r => r.Plate?.Value));
        Assert.Equal([0.9f, 0.6f], readings.Select(r => r.Detection.Confidence));
    }

    [Fact]
    public void Drops_low_confidence_detections_and_caps_the_count()
    {
        var detector = new FakeDetector(
            new PlateDetection(0, 0, 10, 10, 0.1f),
            new PlateDetection(10, 0, 10, 10, 0.5f),
            new PlateDetection(20, 0, 10, 10, 0.8f),
            new PlateDetection(30, 0, 10, 10, 0.7f));
        var pipeline = new PlatePipeline(detector, new FakeRecognizer("ABC1D23"), options: new PlatePipelineOptions { MaxPlates = 2 });

        var readings = pipeline.Process(Frame());

        Assert.Equal([0.8f, 0.7f], readings.Select(r => r.Detection.Confidence));
    }

    [Fact]
    public void No_detections_means_no_recognizer_call()
    {
        var recognizer = new FakeRecognizer("ABC1D23");
        var pipeline = new PlatePipeline(new FakeDetector(), recognizer);

        Assert.Empty(pipeline.Process(Frame()));
        Assert.Empty(recognizer.Seen);
    }

    [Fact]
    public void Unreadable_crop_yields_a_reading_without_a_plate()
    {
        var pipeline = new PlatePipeline(new FakeDetector(new PlateDetection(5, 5, 20, 10, 0.9f)), new FakeRecognizer("123"));

        var reading = Assert.Single(pipeline.Process(Frame()));

        Assert.Null(reading.Plate);
        Assert.False(reading.Reading.IsSuccess);
    }

    [Fact]
    public void Box_outside_the_frame_is_skipped()
    {
        var pipeline = new PlatePipeline(new FakeDetector(new PlateDetection(500, 500, 20, 10, 0.9f)), new FakeRecognizer("ABC1D23"));

        Assert.Empty(pipeline.Process(Frame()));
    }

    [Fact]
    public void Crop_adds_margin_and_clamps_to_the_frame()
    {
        var recognizer = new FakeRecognizer("ABC1D23");
        var options = new PlatePipelineOptions { CropMargin = 0.5f };
        var pipeline = new PlatePipeline(new FakeDetector(new PlateDetection(10, 10, 20, 10, 0.9f)), recognizer, options: options);

        pipeline.Process(Frame());

        var crop = Assert.Single(recognizer.Seen);
        Assert.Equal((40, 20), (crop.Width, crop.Height)); // 20x10 grown by half its size on each side
    }

    [Fact]
    public void Crop_keeps_the_right_pixels()
    {
        var frame = Frame(pixel: (x, y) => (byte)(x + y * 3));

        Assert.True(frame.TryCrop(new PlateDetection(10, 20, 5, 4, 1), 0, out var crop));

        Assert.Equal((5, 4), (crop.Width, crop.Height));
        for (var y = 0; y < 4; y++)
        {
            for (var x = 0; x < 5; x++) Assert.Equal((byte)(10 + x + (20 + y) * 3), crop.Pixels[y * 5 + x]);
        }
    }

    [Fact]
    public void Crop_clamps_a_partly_outside_box()
    {
        Assert.True(Frame().TryCrop(new PlateDetection(-10, -10, 30, 30, 1), 0, out var crop));
        Assert.Equal((20, 20), (crop.Width, crop.Height));
    }

    [Fact]
    public void IoU_of_identical_disjoint_and_half_overlapping_boxes()
    {
        var a = new PlateDetection(0, 0, 10, 10, 1);

        Assert.Equal(1f, a.IoU(a), precision: 5);
        Assert.Equal(0f, a.IoU(new PlateDetection(20, 0, 10, 10, 1)));
        Assert.Equal(1f / 3, a.IoU(new PlateDetection(5, 0, 10, 10, 1)), precision: 5);
    }
}

public class PlatePipelineFallbackTests
{
    private sealed class FakeDetector(params PlateDetection[] boxes) : IPlateDetector
    {
        public int Calls { get; private set; }

        public IReadOnlyList<PlateDetection> Detect(GrayImage frame)
        {
            Calls++;
            return boxes;
        }
    }

    /// <summary>Reads each crop as the plate whose index is the crop's first pixel, with a fixed per-character confidence.</summary>
    private sealed class FakeRecognizer(float confidence, params string[] plates) : IPlateRecognizer
    {
        public IReadOnlyList<CharDistribution> Recognize(GrayImage plate) => RecognizeBatch([plate])[0];

        public IReadOnlyList<IReadOnlyList<CharDistribution>> RecognizeBatch(IReadOnlyList<GrayImage> crops) =>
        [
            .. crops.Select(c => (IReadOnlyList<CharDistribution>)[.. plates[c.Pixels[0]].Select(ch => Distribution(ch, confidence))]),
        ];

        private static CharDistribution Distribution(char c, float confidence)
        {
            var p = new float[PlateAlphabet.Size];
            Array.Fill(p, (1f - confidence) / (PlateAlphabet.Size - 1));
            p[PlateAlphabet.IndexOf(c)] = confidence;
            return CharDistribution.FromProbabilities(p);
        }
    }

    private static GrayImage Frame() => new(new byte[200 * 100], 200, 100); // all zeros: every crop is read as plates[0]

    [Fact]
    public void The_fallback_is_not_used_when_the_first_pass_already_read_a_plate_confidently()
    {
        var first = new FakeDetector(new PlateDetection(10, 10, 60, 20, 0.9f));
        var fallback = new FakeDetector(new PlateDetection(100, 50, 40, 15, 0.8f));
        var pipeline = new PlatePipeline(first, new FakeRecognizer(0.99f, "ABC1D23"), fallback: fallback);

        var readings = pipeline.Process(Frame());

        Assert.Single(readings);
        Assert.Equal(0, fallback.Calls);
    }

    [Fact]
    public void The_fallback_runs_when_the_first_pass_found_nothing_and_its_boxes_are_read()
    {
        var first = new FakeDetector();
        var fallback = new FakeDetector(new PlateDetection(100, 50, 40, 15, 0.8f));
        var pipeline = new PlatePipeline(first, new FakeRecognizer(0.99f, "XYZ9876"), fallback: fallback);

        var readings = pipeline.Process(Frame());

        Assert.Equal(1, fallback.Calls);
        Assert.Equal("XYZ9876", Assert.Single(readings).Plate?.Value);
    }

    [Fact]
    public void The_fallback_runs_when_the_first_pass_only_produced_unsure_readings()
    {
        var first = new FakeDetector(new PlateDetection(10, 10, 60, 20, 0.9f));
        var fallback = new FakeDetector(new PlateDetection(100, 50, 40, 15, 0.8f));
        var pipeline = new PlatePipeline(first, new FakeRecognizer(0.6f, "ABC1D23"), fallback: fallback); // 0.6^7 < 0.5

        var readings = pipeline.Process(Frame());

        Assert.Equal(1, fallback.Calls);
        Assert.Equal(2, readings.Count);
    }

    [Fact]
    public void Fallback_boxes_on_top_of_boxes_already_read_are_dropped_and_the_total_is_capped()
    {
        var first = new FakeDetector(new PlateDetection(10, 10, 60, 20, 0.9f));
        var fallback = new FakeDetector(
            new PlateDetection(12, 11, 60, 20, 0.95f),       // the same plate again: dropped
            new PlateDetection(100, 50, 40, 15, 0.8f),
            new PlateDetection(150, 70, 40, 15, 0.7f));
        var options = new PlatePipelineOptions { MaxPlates = 2 };
        var pipeline = new PlatePipeline(first, new FakeRecognizer(0.6f, "ABC1D23"), options: options, fallback: fallback);

        var readings = pipeline.Process(Frame());

        Assert.Equal(2, readings.Count);
        Assert.Equal([0.9f, 0.8f], readings.Select(r => r.Detection.Confidence));
    }

    [Fact]
    public void Without_a_fallback_nothing_changes()
    {
        var pipeline = new PlatePipeline(new FakeDetector(), new FakeRecognizer(0.99f, "ABC1D23"));

        Assert.Empty(pipeline.Process(Frame()));
    }
}
