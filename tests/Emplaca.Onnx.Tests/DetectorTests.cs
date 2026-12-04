using System.Text.Json;
using Emplaca.Core;
using Emplaca.Onnx;

namespace Emplaca.Onnx.Tests;

/// <summary>Skipped when the detector or its parity fixture is not present (both are generated, not committed).</summary>
public sealed class FactIfDetectorAvailableAttribute : FactAttribute
{
    public FactIfDetectorAvailableAttribute()
    {
        if (ModelFiles.Detector is null || ModelFiles.DetectorParity is null)
        {
            Skip = "models/detector.onnx and models/detector.parity.json not found " +
                   "(see training/scripts/make_detector_parity_fixture.py).";
        }
    }
}

public class DetectorTests
{
    private static GrayImage Frame(int w, int h, byte value = 0) => new(Enumerable.Repeat(value, w * h).ToArray(), w, h);

    [Fact]
    public void Letterbox_of_a_frame_with_the_model_size_is_the_identity()
    {
        var frame = Frame(OnnxPlateDetector.InputWidth, OnnxPlateDetector.InputHeight, 255);
        var dst = new float[OnnxPlateDetector.InputWidth * OnnxPlateDetector.InputHeight];

        var info = OnnxPlateDetector.Letterbox(frame, dst);

        Assert.Equal(new OnnxPlateDetector.LetterboxInfo(1f, 0, 0), info);
        Assert.All(dst, v => Assert.Equal(1f, v));
    }

    [Fact]
    public void Letterbox_keeps_aspect_ratio_centers_the_frame_and_pads_with_gray()
    {
        // 1024x320 -> scale 0.5 -> 512x160, vertical padding of 80 above and below.
        var dst = new float[OnnxPlateDetector.InputWidth * OnnxPlateDetector.InputHeight];

        var info = OnnxPlateDetector.Letterbox(Frame(1024, 320, 255), dst);

        Assert.Equal(0.5f, info.Scale);
        Assert.Equal((0, 80), (info.PadX, info.PadY));
        Assert.Equal(OnnxPlateDetector.PadValue / 255f, dst[10 * OnnxPlateDetector.InputWidth + 100], precision: 5);
        Assert.Equal(1f, dst[160 * OnnxPlateDetector.InputWidth + 100], precision: 3);
        Assert.Equal(OnnxPlateDetector.PadValue / 255f, dst[250 * OnnxPlateDetector.InputWidth + 100], precision: 5);
    }

    [Fact]
    public void Boxes_map_back_to_frame_coordinates_and_are_clamped()
    {
        var info = new OnnxPlateDetector.LetterboxInfo(0.5f, 0, 80);
        var frame = Frame(1024, 320);

        var box = info.ToFrame(100, 100, 200, 120, 0.8f, frame);

        Assert.Equal(new PlateDetection(200, 40, 200, 40, 0.8f), box);
        var clamped = info.ToFrame(-10, 70, 1100, 400, 0.5f, frame);
        Assert.Equal((0f, 0f, 1024f, 320f), (clamped!.Value.X, clamped.Value.Y, clamped.Value.Right, clamped.Value.Bottom));
        Assert.Null(info.ToFrame(100, 10, 200, 20, 0.5f, frame)); // entirely in the padding
    }

    [Fact]
    public void Non_max_suppression_keeps_the_best_of_overlapping_boxes_and_respects_the_limit()
    {
        var kept = OnnxPlateDetector.NonMaxSuppression(
        [
            new PlateDetection(0, 0, 100, 40, 0.6f),
            new PlateDetection(4, 2, 100, 40, 0.9f),   // overlaps the first: wins
            new PlateDetection(300, 0, 100, 40, 0.5f),
            new PlateDetection(600, 0, 100, 40, 0.4f),
        ], limit: 2);

        Assert.Equal([0.9f, 0.5f], kept.Select(d => d.Confidence));
    }

    [Fact]
    public void Rejects_a_recognizer_model_as_detector()
    {
        if (ModelFiles.Model is null) return; // the recognizer model is optional here
        Assert.Throws<InvalidOperationException>(() => new OnnxPlateDetector(ModelFiles.Model));
    }

    private sealed record Sample(GrayImage Image, float[][] Truth, float[][] Expected);

    private static (float Threshold, List<Sample> Samples) Load()
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(ModelFiles.DetectorParity!));
        var root = doc.RootElement;
        var width = root.GetProperty("width").GetInt32();
        var height = root.GetProperty("height").GetInt32();
        static float[][] Rows(JsonElement e) => [.. e.EnumerateArray().Select(r => r.EnumerateArray().Select(v => v.GetSingle()).ToArray())];

        var samples = root.GetProperty("samples").EnumerateArray().Select(s => new Sample(
            new GrayImage(Convert.FromBase64String(s.GetProperty("image").GetString()!), width, height),
            Rows(s.GetProperty("truth")), Rows(s.GetProperty("detections")))).ToList();
        return (root.GetProperty("threshold").GetSingle(), samples);
    }

    [FactIfDetectorAvailable]
    public void Detections_match_python_onnxruntime()
    {
        var (threshold, samples) = Load();
        using var detector = new OnnxPlateDetector(ModelFiles.Detector!, minScore: threshold);

        foreach (var (sample, index) in samples.Select((s, i) => (s, i)))
        {
            var actual = detector.Detect(sample.Image);

            Assert.True(sample.Expected.Length == actual.Count,
                $"scene {index}: expected {sample.Expected.Length} detections, got {actual.Count}");
            for (var k = 0; k < actual.Count; k++)
            {
                var e = sample.Expected[k];
                var a = actual[k];
                Assert.Equal(e[0], a.X, tolerance: 0.5f);
                Assert.Equal(e[1], a.Y, tolerance: 0.5f);
                Assert.Equal(e[2], a.Right, tolerance: 0.5f);
                Assert.Equal(e[3], a.Bottom, tolerance: 0.5f);
                Assert.Equal(e[4], a.Confidence, tolerance: 1e-3f);
            }
        }
    }

    [FactIfDetectorAvailable]
    public void Scaled_up_frames_report_boxes_in_their_own_coordinates()
    {
        var (threshold, samples) = Load();
        using var detector = new OnnxPlateDetector(ModelFiles.Detector!, minScore: threshold);

        // Same scene shown at twice the size: boxes must come back at (about) twice the coordinates.
        var sample = samples.First(s => s.Expected.Length > 0);
        var big = Upscale2x(sample.Image);

        var expected = detector.Detect(sample.Image);
        var actual = detector.Detect(big);

        Assert.NotEmpty(actual);
        var best = actual[0];
        var reference = expected[0];
        Assert.Equal(reference.X * 2, best.X, tolerance: 12f);
        Assert.Equal(reference.Y * 2, best.Y, tolerance: 12f);
        Assert.Equal(reference.Width * 2, best.Width, tolerance: 16f);
    }

    [FactIfDetectorAvailable]
    public void Concurrent_use_is_safe()
    {
        var (threshold, samples) = Load();
        using var detector = new OnnxPlateDetector(ModelFiles.Detector!, minScore: threshold);
        var expected = samples.Select(s => detector.Detect(s.Image).Count).ToArray();

        var actual = new int[samples.Count];
        Parallel.For(0, samples.Count, i => actual[i] = detector.Detect(samples[i].Image).Count);

        Assert.Equal(expected, actual);
    }

    private static GrayImage Upscale2x(GrayImage image)
    {
        var w = image.Width * 2;
        var h = image.Height * 2;
        var pixels = new byte[w * h];
        for (var y = 0; y < h; y++)
        {
            for (var x = 0; x < w; x++) pixels[y * w + x] = image.Pixels[(y / 2) * image.Width + x / 2];
        }
        return new GrayImage(pixels, w, h);
    }
}
