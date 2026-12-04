using Emplaca.Core;
using Emplaca.Tracking;

namespace Emplaca.Cli;

/// <summary>One vehicle: the plate it really has and what the pipeline read in each of its frames, in order.</summary>
internal sealed record Sequence(string Truth, IReadOnlyList<IReadOnlyList<PlateReading>> Frames);

/// <summary>How well single-frame reading and multi-frame voting do on the same sequences.</summary>
internal sealed record TrackSummary(
    int Sequences,
    int Frames,
    double SingleFrameAccuracy,
    double LastFrameAccuracy,
    double MostConfidentFrameAccuracy,
    double VotedAccuracy,
    double TracksPerSequence,
    double ConfirmedRate,
    double ConfirmedAccuracy,
    double MedianFramesToConfirm,
    double FirstConfidentRate,
    double FirstConfidentAccuracy,
    double MedianFramesToFirstConfident,
    double AnyFrameCorrect);

internal static class TrackBench
{
    /// <summary>
    /// Feeds every sequence to a fresh <see cref="PlateTracker"/> and scores the readings against the truth. With
    /// <paramref name="grouped"/> the frames of a sequence are taken to show ONE vehicle (an event with several cameras, whose
    /// boxes do not follow each other): no tracking, every frame's best reading is fused by a <see cref="PlateVoter"/> with the
    /// tracker's own weights. The association of the frames is then given, not measured.
    /// </summary>
    public static TrackSummary Evaluate(IReadOnlyList<Sequence> sequences, TrackerOptions options, bool grouped = false)
    {
        int frames = 0, singleOk = 0, lastOk = 0, bestOk = 0, votedOk = 0, confirmed = 0, confirmedOk = 0, anyOk = 0;
        var tracks = 0;
        var framesToConfirm = new List<int>();
        int firstConfident = 0, firstConfidentOk = 0;
        var framesToFirstConfident = new List<int>();

        foreach (var sequence in sequences)
        {
            var reads = sequence.Frames.Select(TopPlate).ToList();
            frames += reads.Count;
            singleOk += reads.Count(r => r?.Plate.Value == sequence.Truth);
            if (reads.Count > 0 && reads[^1]?.Plate.Value == sequence.Truth) lastOk++;
            var mostConfident = reads.Where(r => r is not null).OrderByDescending(r => r!.JointProbability).FirstOrDefault();
            if (mostConfident?.Plate.Value == sequence.Truth) bestOk++;
            if (reads.Any(r => r?.Plate.Value == sequence.Truth)) anyOk++;  // the ceiling for any way of fusing the frames

            // The obvious alternative to voting for a gate: act on the first single frame that is confident enough.
            var firstIndex = reads.FindIndex(r => r is not null && r.JointProbability >= options.ConfirmProbability);
            if (firstIndex >= 0)
            {
                firstConfident++;
                if (reads[firstIndex]!.Plate.Value == sequence.Truth) firstConfidentOk++;
                framesToFirstConfident.Add(firstIndex + 1);
            }

            string? confirmedText = null;
            var confirmedAt = 0;
            string? votedText;
            if (grouped)
            {
                var voter = new PlateVoter(options: options.Voting);
                var added = 0;
                for (var f = 0; f < sequence.Frames.Count; f++)
                {
                    var best = sequence.Frames[f]
                        .Where(r => r.Distributions.Count == PlateFormats.Length && r.Detection.Confidence >= options.MinDetectionConfidence)
                        .OrderByDescending(r => PlateTracker.FrameWeight(r, options)).FirstOrDefault();
                    if (best is null) continue;
                    voter.Add(best.Distributions, PlateTracker.FrameWeight(best, options));
                    added++;
                    if (confirmedText is null && added >= options.MinFramesToConfirm && voter.Decode().Best is { } now
                        && now.JointProbability >= options.ConfirmProbability)
                    {
                        confirmedText = now.Plate.Value;
                        confirmedAt = f + 1;
                    }
                }
                votedText = voter.Decode().Plate?.Value;
                tracks += added > 0 ? 1 : 0;
            }
            else
            {
                var tracker = new PlateTracker(options);
                var finals = new List<TrackedPlate>();
                for (var f = 0; f < sequence.Frames.Count; f++)
                {
                    var update = tracker.Update(sequence.Frames[f]);
                    finals.AddRange(update.Finished);
                    if (confirmedText is null && update.Confirmed.Count > 0)
                    {
                        // The first confirmation of the sequence is what a gate would act on.
                        confirmedText = update.Confirmed[0].Plate?.Value;
                        confirmedAt = f + 1;
                    }
                }
                finals.AddRange(tracker.Flush());
                tracks += finals.Count;
                votedText = finals.OrderByDescending(t => t.FramesSeen).FirstOrDefault()?.Plate?.Value;
            }
            if (votedText == sequence.Truth) votedOk++;
            if (confirmedText is not null)
            {
                confirmed++;
                if (confirmedText == sequence.Truth) confirmedOk++;
                framesToConfirm.Add(confirmedAt);
            }
        }

        var n = Math.Max(sequences.Count, 1);
        return new TrackSummary(
            sequences.Count, frames,
            frames == 0 ? 0 : (double)singleOk / frames,
            (double)lastOk / n, (double)bestOk / n, (double)votedOk / n,
            (double)tracks / n, (double)confirmed / n,
            confirmed == 0 ? 0 : (double)confirmedOk / confirmed,
            Median(framesToConfirm),
            (double)firstConfident / n,
            firstConfident == 0 ? 0 : (double)firstConfidentOk / firstConfident,
            Median(framesToFirstConfident),
            (double)anyOk / n);
    }

    private static PlateCandidate? TopPlate(IReadOnlyList<PlateReading> frame) =>
        frame.OrderByDescending(r => r.Detection.Confidence).Select(r => r.Reading.Best).FirstOrDefault(b => b is not null);

    internal static double Median(List<int> values)
    {
        if (values.Count == 0) return 0;
        var sorted = values.Order().ToList();
        var middle = sorted.Count / 2;
        return sorted.Count % 2 == 1 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2.0;
    }
}
