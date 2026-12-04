using System.Diagnostics;
using Emplaca.Core;

namespace Emplaca.Cli;

/// <summary>One labeled image of a benchmark set.</summary>
internal sealed record BenchCase(string Path, string Truth, int Sequence = -1, int Frame = 0);

/// <summary>What a reader produced for one image: the best plate (if any) and how sure it was.</summary>
internal sealed record Outcome(bool Detected, string? Plate, double Confidence, IReadOnlyList<string> AllPlates);

/// <summary>Aggregated benchmark numbers.</summary>
internal sealed record BenchSummary(
    int Images,
    int Detected,
    int Correct,
    int AnyCorrect,
    double MeanMs,
    double P95Ms,
    IReadOnlyList<CoverageRow> Coverage)
{
    public double DetectionRate => Images == 0 ? 0 : (double)Detected / Images;

    public double Accuracy => Images == 0 ? 0 : (double)Correct / Images;

    public double ImagesPerSecond => MeanMs <= 0 ? 0 : 1000.0 / MeanMs;
}

/// <summary>Accuracy among the readings whose joint probability is at least <see cref="MinConfidence"/>.</summary>
internal sealed record CoverageRow(double MinConfidence, int Covered, int Correct, int Total)
{
    public double Coverage => Total == 0 ? 0 : (double)Covered / Total;

    public double Accuracy => Covered == 0 ? 0 : (double)Correct / Covered;
}

internal static class Bench
{
    public static readonly double[] ConfidenceLevels = [0.0, 0.5, 0.9, 0.99];

    /// <summary>
    /// Reads <c>labels.csv</c> (header with <c>image_path</c> and <c>plate_text</c>, as written by <c>placa_synth generate</c>);
    /// image paths are relative to the CSV.
    /// </summary>
    public static List<BenchCase> LoadLabels(string csvPath, int limit = 0)
    {
        var lines = File.ReadLines(csvPath).ToList();
        if (lines.Count == 0) throw new InvalidDataException($"'{csvPath}' is empty.");

        var header = lines[0].Split(',').Select(h => h.Trim().Trim('"')).ToList();
        var pathColumn = header.IndexOf("image_path");
        var textColumn = header.IndexOf("plate_text");
        var sequenceColumn = header.IndexOf("sequence");
        var frameColumn = header.IndexOf("frame");
        if (pathColumn < 0 || textColumn < 0)
        {
            throw new InvalidDataException($"'{csvPath}' needs 'image_path' and 'plate_text' columns (found: {string.Join(", ", header)}).");
        }

        var root = Path.GetDirectoryName(Path.GetFullPath(csvPath))!;
        var cases = new List<BenchCase>();
        foreach (var line in lines.Skip(1).Where(l => !string.IsNullOrWhiteSpace(l)))
        {
            var cells = line.Split(',');
            if (cells.Length <= Math.Max(pathColumn, textColumn)) continue;
            cases.Add(new BenchCase(
                Path.Combine(root, cells[pathColumn].Trim().Trim('"')),
                LicensePlate.Normalize(cells[textColumn]),
                sequenceColumn >= 0 && sequenceColumn < cells.Length ? int.Parse(cells[sequenceColumn], System.Globalization.CultureInfo.InvariantCulture) : -1,
                frameColumn >= 0 && frameColumn < cells.Length ? int.Parse(cells[frameColumn], System.Globalization.CultureInfo.InvariantCulture) : 0));
            if (limit > 0 && cases.Count == limit) break;
        }
        return cases;
    }

    /// <summary>Runs <paramref name="read"/> over every case, timing only the reader (image decoding is excluded).</summary>
    public static BenchSummary Run(IReadOnlyList<BenchCase> cases, Func<string, GrayImage> load, Func<GrayImage, Outcome> read, int warmup = 3)
    {
        for (var i = 0; i < Math.Min(warmup, cases.Count); i++) read(load(cases[i].Path));

        var times = new List<double>(cases.Count);
        var outcomes = new List<(BenchCase Case, Outcome Outcome)>(cases.Count);
        foreach (var testCase in cases)
        {
            var image = load(testCase.Path);
            var started = Stopwatch.GetTimestamp();
            var outcome = read(image);
            times.Add(Stopwatch.GetElapsedTime(started).TotalMilliseconds);
            outcomes.Add((testCase, outcome));
        }
        return Summarize(outcomes, times);
    }

    internal static BenchSummary Summarize(IReadOnlyList<(BenchCase Case, Outcome Outcome)> outcomes, IReadOnlyList<double> times)
    {
        var detected = outcomes.Count(o => o.Outcome.Detected);
        var correct = outcomes.Count(o => o.Outcome.Plate == o.Case.Truth);
        var anyCorrect = outcomes.Count(o => o.Outcome.AllPlates.Contains(o.Case.Truth));

        var coverage = ConfidenceLevels.Select(level =>
        {
            var covered = outcomes.Where(o => o.Outcome.Plate is not null && o.Outcome.Confidence >= level).ToList();
            return new CoverageRow(level, covered.Count, covered.Count(o => o.Outcome.Plate == o.Case.Truth), outcomes.Count);
        }).ToList();

        var sorted = times.OrderBy(t => t).ToList();
        var p95 = sorted.Count == 0 ? 0 : sorted[Math.Min(sorted.Count - 1, (int)Math.Ceiling(sorted.Count * 0.95) - 1)];
        return new BenchSummary(outcomes.Count, detected, correct, anyCorrect, times.Count == 0 ? 0 : times.Average(), p95, coverage);
    }
}
