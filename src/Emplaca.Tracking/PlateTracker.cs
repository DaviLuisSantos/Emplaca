using Emplaca.Core;

namespace Emplaca.Tracking;

/// <summary>Options for <see cref="PlateTracker"/>.</summary>
public sealed record TrackerOptions
{
    /// <summary>A detection can continue a track if its box overlaps the track's last box by at least this IoU, or it is close enough (see <see cref="MaxCenterDistance"/>). Defaults to 0.1.</summary>
    public float MinIoU { get; init; } = 0.1f;

    /// <summary>
    /// Alternative to <see cref="MinIoU"/> for fast vehicles at low frame rates, where consecutive boxes may not overlap:
    /// the centers may be at most this many plate widths apart. Defaults to 1.5.
    /// </summary>
    public float MaxCenterDistance { get; init; } = 1.5f;

    /// <summary>A plate cannot grow or shrink by more than this factor between two frames. Defaults to 2.</summary>
    public float MaxScaleChange { get; init; } = 2f;

    /// <summary>A track that is not seen for more than this many frames is finished. Defaults to 5.</summary>
    public int MaxMissedFrames { get; init; } = 5;

    /// <summary>Frames needed before a track can be confirmed. Defaults to 2.</summary>
    public int MinFramesToConfirm { get; init; } = 2;

    /// <summary>Joint probability of the fused reading needed to confirm a track. Defaults to 0.9.</summary>
    public double ConfirmProbability { get; init; } = 0.9;

    /// <summary>Detections below this score do not start or continue tracks. Defaults to 0.3.</summary>
    public float MinDetectionConfidence { get; init; } = 0.3f;

    /// <summary>
    /// Each frame's weight is multiplied by its own reading's joint probability raised to this exponent, so frames the recognizer
    /// is sure about count more than frames it is unsure about. The recognizer's per-character probabilities are overconfident on
    /// small, blurred plates, but the joint probability of the whole reading is well calibrated, so it is the better measure of
    /// how far to trust a frame. 0 weights frames equally; large values approach "take the most confident frame". Defaults to 2
    /// (chosen on synthetic approach sequences: equal weights did not beat simply taking the most confident frame).
    /// </summary>
    public float ConfidenceExponent { get; init; } = 2f;

    /// <summary>Voting options for each track.</summary>
    public VotingOptions Voting { get; init; } = new();
}

/// <summary>A snapshot of one vehicle's plate across the frames seen so far.</summary>
/// <param name="Id">Track number, unique within a tracker.</param>
/// <param name="LastDetection">Where the plate was last seen.</param>
/// <param name="FramesSeen">Number of frames the plate was read in.</param>
/// <param name="FirstFrame">Index (0-based, counted by <see cref="PlateTracker.Update"/> calls) of the first frame.</param>
/// <param name="LastFrame">Index of the last frame the plate was seen in.</param>
/// <param name="Consensus">The decoded fused reading.</param>
/// <param name="Distributions">The fused per-position distributions behind <paramref name="Consensus"/>.</param>
/// <param name="IsConfirmed">True once the reading met the confirmation criteria; stays true for the rest of the track.</param>
public sealed record TrackedPlate(
    int Id,
    PlateDetection LastDetection,
    int FramesSeen,
    int FirstFrame,
    int LastFrame,
    PlateDecodeResult Consensus,
    IReadOnlyList<CharDistribution> Distributions,
    bool IsConfirmed)
{
    /// <summary>The consensus plate, or null when no valid plate could be decoded.</summary>
    public LicensePlate? Plate => Consensus.Plate;

    /// <summary>Joint probability of the consensus plate, 0 when there is none.</summary>
    public double Probability => Consensus.Best?.JointProbability ?? 0;
}

/// <summary>What changed after one frame.</summary>
/// <param name="Active">Every track still open, including the ones in <paramref name="Confirmed"/>.</param>
/// <param name="Confirmed">Tracks that reached the confirmation criteria in this frame (each track appears here at most once).</param>
/// <param name="Finished">Tracks that ended in this frame (not seen for too long), with their final reading.</param>
public sealed record TrackerUpdate(
    IReadOnlyList<TrackedPlate> Active,
    IReadOnlyList<TrackedPlate> Confirmed,
    IReadOnlyList<TrackedPlate> Finished);

/// <summary>
/// Follows plates from frame to frame and fuses each vehicle's readings (<see cref="PlateVoter"/>). Call
/// <see cref="Update"/> once per frame, in order, with that frame's readings (an empty list is fine and ages the tracks), and
/// <see cref="Flush"/> at the end of the stream. Not thread-safe: use one tracker per camera.
/// </summary>
public sealed class PlateTracker
{
    private readonly TrackerOptions _options;
    private readonly PlateDecoder _decoder;
    private readonly List<Track> _tracks = [];
    private int _frame = -1;
    private int _nextId = 1;

    /// <summary>Creates a tracker.</summary>
    public PlateTracker(TrackerOptions? options = null, PlateDecoder? decoder = null)
    {
        _options = options ?? new TrackerOptions();
        _decoder = decoder ?? new PlateDecoder();
        ArgumentOutOfRangeException.ThrowIfLessThan(_options.MaxScaleChange, 1f);
        ArgumentOutOfRangeException.ThrowIfNegative(_options.MaxMissedFrames);
    }

    /// <summary>Processes the readings of the next frame. Readings without distributions are ignored.</summary>
    public TrackerUpdate Update(IReadOnlyList<PlateReading> readings)
    {
        ArgumentNullException.ThrowIfNull(readings);
        _frame++;

        var usable = readings
            .Where(r => r.Distributions.Count == PlateFormats.Length && r.Detection.Confidence >= _options.MinDetectionConfidence)
            .ToList();
        var assigned = Associate(usable);

        var confirmed = new List<TrackedPlate>();
        foreach (var (reading, track) in assigned)
        {
            var wasConfirmed = track.Confirmed;
            track.Add(reading, _frame, _options);
            if (!wasConfirmed && track.TryConfirm(_options)) confirmed.Add(track.Snapshot());
        }

        var finished = new List<TrackedPlate>();
        foreach (var track in _tracks.Where(t => _frame - t.LastFrame > _options.MaxMissedFrames).ToList())
        {
            finished.Add(track.Snapshot());
            _tracks.Remove(track);
        }

        return new TrackerUpdate([.. _tracks.Select(t => t.Snapshot())], confirmed, finished);
    }

    /// <summary>
    /// How much one frame's reading counts in the vote: the detector's confidence times the reading's own probability raised to
    /// <see cref="TrackerOptions.ConfidenceExponent"/>. Exposed so callers that already know which frames show the same vehicle
    /// (several cameras at one gate, say) can fuse them with <see cref="PlateVoter"/> using the very same rule.
    /// </summary>
    public static float FrameWeight(PlateReading reading, TrackerOptions options)
    {
        ArgumentNullException.ThrowIfNull(reading);
        ArgumentNullException.ThrowIfNull(options);
        var weight = Math.Clamp(reading.Detection.Confidence, 0.1f, 1f);
        if (options.ConfidenceExponent > 0)
        {
            var joint = reading.Reading.Best?.JointProbability ?? 0.0;
            weight *= Math.Max(0.001f, MathF.Pow((float)joint, options.ConfidenceExponent));
        }
        return weight;
    }

    /// <summary>Ends the stream: finishes and returns every open track.</summary>
    public IReadOnlyList<TrackedPlate> Flush()
    {
        var finished = _tracks.Select(t => t.Snapshot()).ToList();
        _tracks.Clear();
        return finished;
    }

    /// <summary>Greedy matching by distance between the box centers (in plate widths); unmatched readings start new tracks.</summary>
    private List<(PlateReading Reading, Track Track)> Associate(List<PlateReading> readings)
    {
        var candidates = new List<(double Cost, int Reading, Track Track)>();
        for (var i = 0; i < readings.Count; i++)
        {
            foreach (var track in _tracks)
            {
                if (Cost(track.Last, readings[i].Detection) is { } cost) candidates.Add((cost, i, track));
            }
        }

        var assigned = new List<(PlateReading, Track)>();
        var usedReadings = new HashSet<int>();
        var usedTracks = new HashSet<Track>();
        foreach (var (_, index, track) in candidates.OrderBy(static c => c.Cost))
        {
            if (usedReadings.Contains(index) || usedTracks.Contains(track)) continue;
            usedReadings.Add(index);
            usedTracks.Add(track);
            assigned.Add((readings[index], track));
        }

        for (var i = 0; i < readings.Count; i++)
        {
            if (usedReadings.Contains(i)) continue;
            var track = new Track(_nextId++, _frame, _options.Voting, _decoder);
            _tracks.Add(track);
            assigned.Add((readings[i], track));
        }
        return assigned;
    }

    private double? Cost(PlateDetection last, PlateDetection next)
    {
        var scale = next.Width / last.Width;
        if (scale > _options.MaxScaleChange || scale < 1f / _options.MaxScaleChange) return null;

        var dx = (next.X + next.Width / 2) - (last.X + last.Width / 2);
        var dy = (next.Y + next.Height / 2) - (last.Y + last.Height / 2);
        var distance = Math.Sqrt(dx * dx + dy * dy) / Math.Max(last.Width, next.Width);

        var overlaps = last.IoU(next) >= _options.MinIoU;
        return overlaps || distance <= _options.MaxCenterDistance ? distance : null;
    }

    private sealed class Track
    {
        private readonly PlateVoter _voter;

        public Track(int id, int firstFrame, VotingOptions voting, PlateDecoder decoder)
        {
            Id = id;
            FirstFrame = firstFrame;
            LastFrame = firstFrame;
            _voter = new PlateVoter(decoder, voting);
        }

        public int Id { get; }

        public int FirstFrame { get; }

        public int LastFrame { get; private set; }

        public PlateDetection Last { get; private set; }

        public bool Confirmed { get; private set; }

        public void Add(PlateReading reading, int frame, TrackerOptions options)
        {
            _voter.Add(reading.Distributions, FrameWeight(reading, options));
            Last = reading.Detection;
            LastFrame = frame;
        }

        public bool TryConfirm(TrackerOptions options)
        {
            if (_voter.Frames < options.MinFramesToConfirm) return false;
            if (_voter.Decode().Best is not { } best || best.JointProbability < options.ConfirmProbability) return false;
            return Confirmed = true;
        }

        public TrackedPlate Snapshot() =>
            new(Id, Last, _voter.Frames, FirstFrame, LastFrame, _voter.Decode(), _voter.Combined, Confirmed);
    }
}
