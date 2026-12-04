using System.Text.Json;
using Emplaca.Core;
using Emplaca.Onnx;

namespace Emplaca.Onnx.Tests;

/// <summary>Skipped when the model or its parity fixture is not present (both are generated, not committed).</summary>
public sealed class FactIfModelAvailableAttribute : FactAttribute
{
    public FactIfModelAvailableAttribute()
    {
        if (ModelFiles.Model is null || ModelFiles.Parity is null)
        {
            Skip = "models/recognizer.onnx and models/recognizer.parity.json not found " +
                   "(see training/scripts/make_parity_fixture.py).";
        }
    }
}

internal static class ModelFiles
{
    public static string? Model { get; } = Find("recognizer.onnx");

    public static string? Parity { get; } = Find("recognizer.parity.json");

    public static string? Detector { get; } = Find("detector.onnx");

    public static string? DetectorParity { get; } = Find("detector.parity.json");

    private static string? Find(string fileName)
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            var candidate = Path.Combine(dir.FullName, "models", fileName);
            if (File.Exists(candidate)) return candidate;
        }
        return null;
    }
}

/// <summary>
/// Replays the Python-generated fixture: same pixels in, same probabilities and same decoded plate out.
/// This is what guarantees that training (Python) and inference (.NET) agree.
/// </summary>
public class ModelParityTests
{
    private sealed record Sample(string Truth, string Decoded, GrayImage Image, float[][] Probs);

    private static List<Sample> LoadSamples()
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(ModelFiles.Parity!));
        var root = doc.RootElement;
        var width = root.GetProperty("width").GetInt32();
        var height = root.GetProperty("height").GetInt32();

        var samples = new List<Sample>();
        foreach (var s in root.GetProperty("samples").EnumerateArray())
        {
            var pixels = Convert.FromBase64String(s.GetProperty("image").GetString()!);
            var probs = s.GetProperty("probs").EnumerateArray()
                .Select(pos => pos.EnumerateArray().Select(v => v.GetSingle()).ToArray())
                .ToArray();
            samples.Add(new Sample(
                s.GetProperty("truth").GetString()!,
                s.GetProperty("decoded").GetString()!,
                new GrayImage(pixels, width, height),
                probs));
        }
        return samples;
    }

    [FactIfModelAvailable]
    public void Probabilities_match_python_onnxruntime()
    {
        using var recognizer = new OnnxPlateRecognizer(ModelFiles.Model!);

        foreach (var sample in LoadSamples())
        {
            var positions = recognizer.Recognize(sample.Image);

            Assert.Equal(PlateFormats.Length, positions.Count);
            for (var p = 0; p < positions.Count; p++)
            {
                for (var s = 0; s < PlateAlphabet.Size; s++)
                {
                    Assert.InRange(Math.Abs(positions[p][s] - sample.Probs[p][s]), 0f, 1e-4f);
                }
            }
        }
    }

    [FactIfModelAvailable]
    public void Decoded_plates_match_python_decoder()
    {
        using var recognizer = new OnnxPlateRecognizer(ModelFiles.Model!);
        var reader = new PlateReader(recognizer);
        var samples = LoadSamples();

        var results = reader.ReadBatch([.. samples.Select(s => s.Image)]);

        for (var i = 0; i < samples.Count; i++)
        {
            Assert.True(results[i].IsSuccess, $"sample {i} failed to decode");
            Assert.Equal(samples[i].Decoded, results[i].Plate!.Value.Value);
        }
    }

    [FactIfModelAvailable]
    public void Batch_and_single_inference_agree()
    {
        using var recognizer = new OnnxPlateRecognizer(ModelFiles.Model!);
        var samples = LoadSamples().Take(6).ToList();

        var batch = recognizer.RecognizeBatch([.. samples.Select(s => s.Image)]);

        for (var i = 0; i < samples.Count; i++)
        {
            var single = recognizer.Recognize(samples[i].Image);
            for (var p = 0; p < PlateFormats.Length; p++)
            {
                Assert.Equal(single[p].Best().Symbol, batch[i][p].Best().Symbol);
                Assert.InRange(Math.Abs(single[p].Best().Probability - batch[i][p].Best().Probability), 0f, 1e-5f);
            }
        }
    }

    [FactIfModelAvailable]
    public void Concurrent_use_is_safe()
    {
        using var recognizer = new OnnxPlateRecognizer(ModelFiles.Model!);
        var samples = LoadSamples();
        var expected = samples.Select(s => s.Decoded).ToArray();
        var reader = new PlateReader(recognizer);

        var actual = new string[samples.Count];
        Parallel.For(0, samples.Count, i => actual[i] = reader.Read(samples[i].Image).Plate!.Value.Value);

        Assert.Equal(expected, actual);
    }

    [FactIfModelAvailable]
    public void Images_of_other_sizes_are_resized_and_still_read()
    {
        using var recognizer = new OnnxPlateRecognizer(ModelFiles.Model!);
        var sample = LoadSamples().First();

        // Upscale 2x with nearest neighbor, then let the recognizer bring it back down to 192x64.
        var (w, h) = (sample.Image.Width * 2, sample.Image.Height * 2);
        var big = new byte[w * h];
        for (var y = 0; y < h; y++)
        {
            for (var x = 0; x < w; x++) big[y * w + x] = sample.Image.Pixels[(y / 2) * sample.Image.Width + x / 2];
        }

        var original = recognizer.Recognize(sample.Image);
        var resized = recognizer.Recognize(new GrayImage(big, w, h));

        // 2x nearest-neighbor then exact 2x area downscale is lossless, so the readings must coincide.
        for (var p = 0; p < PlateFormats.Length; p++)
        {
            Assert.Equal(original[p].Best().Symbol, resized[p].Best().Symbol);
            Assert.InRange(Math.Abs(original[p].Best().Probability - resized[p].Best().Probability), 0f, 1e-3f);
        }
    }

    [Fact]
    public void Invalid_model_bytes_are_rejected()
    {
        Assert.ThrowsAny<Exception>(() => new OnnxPlateRecognizer([1, 2, 3]));
    }

    [Fact]
    public void Missing_model_file_is_rejected()
    {
        Assert.ThrowsAny<Exception>(() => new OnnxPlateRecognizer(Path.Combine(Path.GetTempPath(), "does-not-exist.onnx")));
    }
}
