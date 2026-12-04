using Emplaca.Core;
using Emplaca.Tracking;
using static Emplaca.Tracking.Tests.TestData;

namespace Emplaca.Tracking.Tests;

public class PlateTrackerTests
{
    [Fact]
    public void One_vehicle_over_several_frames_is_one_track_confirmed_once()
    {
        var tracker = new PlateTracker();
        var confirmations = 0;
        TrackerUpdate last = null!;

        for (var f = 0; f < 4; f++)
        {
            last = tracker.Update([Reading("ABC1D23", 100 + f * 30, 200, 100 + f * 15)]);
            confirmations += last.Confirmed.Count;
        }

        Assert.Equal(1, confirmations);
        var track = Assert.Single(last.Active);
        Assert.Equal(4, track.FramesSeen);
        Assert.Equal("ABC1D23", track.Plate!.Value.Value);
        Assert.True(track.IsConfirmed);
        Assert.Equal((0, 3), (track.FirstFrame, track.LastFrame));
    }

    [Fact]
    public void A_track_is_not_confirmed_before_the_minimum_frames_or_the_probability()
    {
        var tracker = new PlateTracker(new TrackerOptions { MinFramesToConfirm = 3 });

        Assert.Empty(tracker.Update([Reading("ABC1D23", 100, 200)]).Confirmed);
        Assert.Empty(tracker.Update([Reading("ABC1D23", 110, 200)]).Confirmed);
        Assert.Single(tracker.Update([Reading("ABC1D23", 120, 200)]).Confirmed);

        // A doubt that every frame shares (B or D, 60/40) is not resolved by seeing it again.
        var unsure = new PlateTracker();
        for (var f = 0; f < 5; f++)
        {
            Assert.Empty(unsure.Update([Reading("ABC1D23", 100, 200, doubts: (1, 'D', 0.4f))]).Confirmed);
        }
    }

    [Fact]
    public void Two_vehicles_side_by_side_stay_separate()
    {
        var tracker = new PlateTracker();
        TrackerUpdate last = null!;
        for (var f = 0; f < 3; f++)
        {
            last = tracker.Update([Reading("ABC1D23", 50 + f * 5, 100), Reading("XYZ9K87", 600 + f * 5, 300)]);
        }

        Assert.Equal(2, last.Active.Count);
        Assert.Equal(["ABC1D23", "XYZ9K87"], last.Active.OrderBy(t => t.Id).Select(t => t.Plate!.Value.Value));
        Assert.All(last.Active, t => Assert.Equal(3, t.FramesSeen));
    }

    [Fact]
    public void Association_prefers_the_nearest_box_regardless_of_reading_order()
    {
        var tracker = new PlateTracker();
        tracker.Update([Reading("ABC1D23", 100, 100), Reading("XYZ9K87", 160, 100)]);

        // The readings arrive in the opposite order; each must still continue its own track.
        var update = tracker.Update([Reading("XYZ9K87", 165, 100), Reading("ABC1D23", 105, 100)]);

        Assert.Equal(2, update.Active.Count);
        Assert.All(update.Active, t => Assert.Equal(2, t.FramesSeen));
    }

    [Fact]
    public void A_vehicle_that_disappears_is_finished_after_the_allowed_missed_frames()
    {
        var tracker = new PlateTracker(new TrackerOptions { MaxMissedFrames = 2 });
        tracker.Update([Reading("ABC1D23", 100, 100)]);
        tracker.Update([Reading("ABC1D23", 105, 100)]);

        Assert.Empty(tracker.Update([]).Finished);
        Assert.Empty(tracker.Update([]).Finished);
        var update = tracker.Update([]);

        var finished = Assert.Single(update.Finished);
        Assert.Equal("ABC1D23", finished.Plate!.Value.Value);
        Assert.Equal(2, finished.FramesSeen);
        Assert.Empty(update.Active);
    }

    [Fact]
    public void A_track_survives_a_short_gap()
    {
        var tracker = new PlateTracker();
        tracker.Update([Reading("ABC1D23", 100, 100)]);
        tracker.Update([]);
        tracker.Update([]);

        var update = tracker.Update([Reading("ABC1D23", 110, 100)]);

        var track = Assert.Single(update.Active);
        Assert.Equal(2, track.FramesSeen);
    }

    [Fact]
    public void Flush_returns_the_open_tracks_and_empties_the_tracker()
    {
        var tracker = new PlateTracker();
        tracker.Update([Reading("ABC1D23", 100, 100)]);

        var flushed = tracker.Flush();

        Assert.Equal("ABC1D23", Assert.Single(flushed).Plate!.Value.Value);
        Assert.Empty(tracker.Flush());
        Assert.Empty(tracker.Update([]).Active);
    }

    [Fact]
    public void A_fast_vehicle_whose_boxes_do_not_overlap_is_still_followed()
    {
        var tracker = new PlateTracker();
        tracker.Update([Reading("ABC1D23", 100, 100, width: 100)]);

        // 1.2 plate widths away: no overlap, but within MaxCenterDistance.
        var update = tracker.Update([Reading("ABC1D23", 220, 100, width: 100)]);

        Assert.Equal(2, Assert.Single(update.Active).FramesSeen);
    }

    [Fact]
    public void A_much_bigger_plate_at_the_same_place_is_a_different_vehicle()
    {
        var tracker = new PlateTracker();
        tracker.Update([Reading("ABC1D23", 100, 100, width: 60)]);

        var update = tracker.Update([Reading("XYZ9K87", 100, 100, width: 200)]);

        Assert.Equal(2, update.Active.Count);
    }

    [Fact]
    public void Weak_detections_and_readings_without_distributions_are_ignored()
    {
        var tracker = new PlateTracker();
        var weak = Reading("ABC1D23", 100, 100, confidence: 0.1f);
        var bare = new PlateReading(new PlateDetection(300, 100, 100, 32, 0.9f), new PlateDecoder().Decode("ABC1D23"));

        Assert.Empty(tracker.Update([weak, bare]).Active);
    }

    [Fact]
    public void Voting_across_frames_corrects_a_bad_frame()
    {
        var tracker = new PlateTracker();
        // First frame misreads B as D (D ahead), the next two see it right.
        tracker.Update([Reading("ABC1D23", 100, 100, doubts: (1, 'D', 0.55f))]);
        tracker.Update([Reading("ABC1D23", 110, 100, doubts: (1, 'D', 0.2f))]);
        tracker.Update([Reading("ABC1D23", 120, 100, doubts: (1, 'D', 0.2f))]);

        var track = Assert.Single(tracker.Flush());

        Assert.Equal("ABC1D23", track.Plate!.Value.Value);
    }

    [Fact]
    public void A_frame_the_recognizer_is_unsure_about_counts_less_than_a_confident_one()
    {
        // Three vague frames that lean to D at position 1, one sharp frame that says B. With equal weights the three vote D;
        // weighted by each reading's own confidence the sharp frame prevails.
        PlateReading[] frames =
        [
            Reading("ADC1D23", 100, 100, charConfidence: 0.5f),
            Reading("ADC1D23", 105, 100, charConfidence: 0.5f),
            Reading("ADC1D23", 110, 100, charConfidence: 0.5f),
            Reading("ABC1D23", 115, 100, charConfidence: 0.99f),
        ];

        static string Run(PlateReading[] frames, float exponent)
        {
            var tracker = new PlateTracker(new TrackerOptions { ConfidenceExponent = exponent, Voting = new VotingOptions { MaxEffectiveFrames = 100f } });
            foreach (var frame in frames) tracker.Update([frame]);
            return Assert.Single(tracker.Flush()).Plate!.Value.Value;
        }

        Assert.Equal("ADC1D23", Run(frames, exponent: 0f));
        Assert.Equal("ABC1D23", Run(frames, exponent: 2f));
    }

    [Fact]
    public void Frame_weight_is_the_detector_confidence_times_the_readings_own_probability_to_the_exponent()
    {
        var sure = Reading("ABC1D23", 100, 100, confidence: 0.8f, charConfidence: 0.995f);
        var unsure = Reading("ABC1D23", 100, 100, confidence: 0.8f, charConfidence: 0.7f);

        Assert.Equal(0.8f, PlateTracker.FrameWeight(sure, new TrackerOptions { ConfidenceExponent = 0f }));
        Assert.True(PlateTracker.FrameWeight(sure, new TrackerOptions()) > 5 * PlateTracker.FrameWeight(unsure, new TrackerOptions()));
        Assert.Equal(0.1f, PlateTracker.FrameWeight(Reading("ABC1D23", 0, 0, confidence: 0.01f), new TrackerOptions { ConfidenceExponent = 0f }));
        Assert.Throws<ArgumentNullException>(() => PlateTracker.FrameWeight(null!, new TrackerOptions()));
    }

    [Fact]
    public void Updating_with_nothing_on_a_fresh_tracker_is_fine()
    {
        var update = new PlateTracker().Update([]);

        Assert.Empty(update.Active);
        Assert.Empty(update.Confirmed);
        Assert.Empty(update.Finished);
    }
}
