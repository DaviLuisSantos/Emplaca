using Emplaca.Core;
using Emplaca.Onnx;

namespace Emplaca.Cli;

/// <summary>The loaded models shared by the commands: <c>--models dir</c> or a <c>models/</c> folder found above the working directory.</summary>
internal sealed class Engine : IDisposable
{
    private readonly OnnxPlateRecognizer _recognizer;
    private readonly OnnxPlateDetector? _detector;

    private readonly FrameMask? _mask;

    private Engine(OnnxPlateRecognizer recognizer, OnnxPlateDetector? detector, IPlateDetector? used, IPlateDetector? fallback, PlatePipelineOptions options, FrameMask? mask)
    {
        _mask = mask;
        _recognizer = recognizer;
        _detector = detector;
        Reader = new PlateReader(recognizer);
        if (used is not null) Pipeline = new PlatePipeline(used, recognizer, options: options, fallback: fallback);
    }

    /// <summary>Reads already-cropped plate images.</summary>
    public PlateReader Reader { get; }

    /// <summary>Finds and reads plates in full frames; null when loaded without a detector.</summary>
    public PlatePipeline? Pipeline { get; }

    /// <summary>Loads an image as a frame, with the <c>--mask-header</c> applied when it was given.</summary>
    public GrayImage LoadFrame(string path)
    {
        var image = ImageLoader.Load(path);
        return _mask is null ? image : _mask.Apply(image);
    }

    public static Engine Load(Options options, bool needDetector)
    {
        var mask = FrameMask.Parse(options.Get("mask-header"));
        var directory = options.Get("models");
        var recognizerPath = options.Get("recognizer") ?? Locate("recognizer.onnx", directory);
        var detectorPath = needDetector ? options.Get("detector") ?? Locate("detector.onnx", directory) : null;
        var pipelineOptions = new PlatePipelineOptions
        {
            MinDetectionConfidence = options.GetFloat("min-confidence", new PlatePipelineOptions().MinDetectionConfidence),
            MaxPlates = options.GetInt("max-plates", new PlatePipelineOptions().MaxPlates),
            FallbackBelowProbability = options.GetFloat("fallback-below", (float)new PlatePipelineOptions().FallbackBelowProbability),
        };

        // --threads N: at most N CPU threads per model, to measure speed as on a small device (default: ONNX Runtime decides)
        var threads = options.GetInt("threads", 0);
        if (threads < 0) throw new UsageException("--threads must be 0 (automatic) or more.");
        using var recognizerOptions = Threads(threads);
        using var detectorOptions = Threads(threads);
        var recognizer = new OnnxPlateRecognizer(recognizerPath, recognizerOptions);
        try
        {
            var detector = detectorPath is null ? null
                : new OnnxPlateDetector(detectorPath, detectorOptions, minScore: options.GetFloat("detector-min-score", 0.1f));
            var tileWidth = options.GetInt("tile", 0);
            var always = options.Flag("tile-always");
            IPlateDetector? used = detector, fallback = null;
            if (detector is not null && tileWidth > 0)
            {
                var tileHeight = (int)Math.Round(tileWidth / 1.6);
                var roiText = options.Get("tile-roi");
                TileRegion? roi;
                try { roi = roiText is null ? null : TileRegion.Parse(roiText); }
                catch (FormatException e) { throw new UsageException("--tile-roi: " + e.Message); }
                if (always) used = new TiledPlateDetector(detector, tileWidth, tileHeight, region: roi);
                else fallback = new TiledPlateDetector(detector, tileWidth, tileHeight, includeFullFrame: false, region: roi);
            }
            return new Engine(recognizer, detector, used, fallback, pipelineOptions, mask);
        }
        catch
        {
            recognizer.Dispose();
            throw;
        }
    }

    /// <summary>Session options limited to <paramref name="threads"/> intra-op threads (one inter-op thread); null for 0 (automatic).</summary>
    internal static Microsoft.ML.OnnxRuntime.SessionOptions? Threads(int threads) =>
        threads <= 0 ? null : new Microsoft.ML.OnnxRuntime.SessionOptions { IntraOpNumThreads = threads, InterOpNumThreads = 1 };

    /// <summary>Explicit directory, or the nearest <c>models/</c> folder above the working directory or the executable.</summary>
    internal static string Locate(string fileName, string? directory)
    {
        if (directory is not null)
        {
            var explicitPath = Path.Combine(directory, fileName);
            return File.Exists(explicitPath) ? explicitPath : throw new FileNotFoundException($"'{fileName}' not found in '{directory}'.");
        }

        foreach (var start in new[] { Directory.GetCurrentDirectory(), AppContext.BaseDirectory })
        {
            for (var dir = new DirectoryInfo(start); dir is not null; dir = dir.Parent)
            {
                var candidate = Path.Combine(dir.FullName, "models", fileName);
                if (File.Exists(candidate)) return candidate;
            }
        }
        throw new FileNotFoundException($"'{fileName}' not found. Pass --models <dir> (or --recognizer/--detector <file>).");
    }

    public void Dispose()
    {
        _detector?.Dispose();
        _recognizer.Dispose();
    }
}
