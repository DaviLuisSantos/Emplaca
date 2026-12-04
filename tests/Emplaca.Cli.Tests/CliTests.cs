using Emplaca.Cli;
using Emplaca.Core;
using Emplaca.Tracking;

namespace Emplaca.Cli.Tests;

public class OptionsTests
{
    [Fact]
    public void Parses_values_flags_and_positionals()
    {
        var o = Options.Parse(["a.png", "--models", "m", "--crop", "b.png", "--limit", "5"], "crop");

        Assert.Equal(["a.png", "b.png"], o.Positional);
        Assert.Equal("m", o.Get("models"));
        Assert.True(o.Flag("crop"));
        Assert.Equal(5, o.GetInt("limit", 0));
        Assert.Equal(0.3f, o.GetFloat("min-confidence", 0.3f));
    }

    [Fact]
    public void Missing_value_and_bad_numbers_are_usage_errors()
    {
        Assert.Throws<UsageException>(() => Options.Parse(["--models"]));
        Assert.Throws<UsageException>(() => Options.Parse(["--limit", "x"]).GetInt("limit", 0));
        Assert.Throws<UsageException>(() => Options.Parse(["--min-confidence", "x"]).GetFloat("min-confidence", 0));
    }

    [Fact]
    public void Unknown_options_are_reported()
    {
        var o = Options.Parse(["--modles", "m"]);
        o.Get("models");

        var e = Assert.Throws<UsageException>(o.EnsureAllUsed);
        Assert.Contains("--modles", e.Message);
    }

    [Fact]
    public void Float_parsing_ignores_the_machine_culture()
    {
        Assert.Equal(0.25f, Options.Parse(["--min-confidence", "0.25"]).GetFloat("min-confidence", 0));
    }
}

public class BenchTests
{
    private static (BenchCase, Outcome) Row(string truth, string? plate, double confidence, params string[] all) =>
        (new BenchCase("x", truth), new Outcome(plate is not null, plate, confidence, all.Length == 0 && plate is not null ? [plate] : all));

    [Fact]
    public void Summary_counts_detection_accuracy_and_coverage()
    {
        var summary = Bench.Summarize(
        [
            Row("ABC1D23", "ABC1D23", 0.99),
            Row("ABC1D23", "ABC1D28", 0.40),          // wrong, low confidence
            Row("ABC1D23", null, 0),                  // nothing found
            Row("ABC1D23", "XYZ9999", 0.95, "XYZ9999", "ABC1D23"), // wrong top plate, right one second
        ], [1, 2, 3, 4]);

        Assert.Equal((4, 3, 1, 2), (summary.Images, summary.Detected, summary.Correct, summary.AnyCorrect));
        Assert.Equal(0.25, summary.Accuracy);
        Assert.Equal(2.5, summary.MeanMs);

        var at90 = summary.Coverage.Single(c => c.MinConfidence == 0.9);
        Assert.Equal((2, 1), (at90.Covered, at90.Correct));
        Assert.Equal(0.5, at90.Coverage);
        Assert.Equal(0.5, at90.Accuracy);
    }

    [Fact]
    public void Latency_percentile_uses_the_nearest_rank()
    {
        var rows = Enumerable.Range(0, 20).Select(_ => Row("ABC1D23", "ABC1D23", 1.0)).ToList();
        var summary = Bench.Summarize(rows, Enumerable.Range(1, 20).Select(i => (double)i).ToList());

        Assert.Equal(19, summary.P95Ms);
    }

    [Fact]
    public void Empty_run_does_not_divide_by_zero()
    {
        var summary = Bench.Summarize([], []);

        Assert.Equal(0, summary.Accuracy);
        Assert.Equal(0, summary.ImagesPerSecond);
    }

    [Fact]
    public void Labels_are_read_relative_to_the_csv_and_normalized()
    {
        var dir = Directory.CreateTempSubdirectory().FullName;
        try
        {
            var csv = Path.Combine(dir, "labels.csv");
            File.WriteAllText(csv, "image_path,plate_text,format\nimages/1.png,abc-1d23,mercosul\nimages/2.png,XYZ9876,legacy\n");

            var cases = Bench.LoadLabels(csv);

            Assert.Equal(["ABC1D23", "XYZ9876"], cases.Select(c => c.Truth));
            Assert.Equal(Path.Combine(dir, "images/1.png"), cases[0].Path);
            Assert.Single(Bench.LoadLabels(csv, limit: 1));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void Labels_without_the_expected_columns_are_rejected()
    {
        var csv = Path.GetTempFileName();
        try
        {
            File.WriteAllText(csv, "file,text\na.png,ABC1D23\n");
            Assert.Throws<InvalidDataException>(() => Bench.LoadLabels(csv));
        }
        finally
        {
            File.Delete(csv);
        }
    }

    [Fact]
    public void Run_times_only_the_reader_and_skips_warmup_in_the_results()
    {
        var cases = Enumerable.Range(0, 5).Select(i => new BenchCase($"{i}", "ABC1D23")).ToList();
        var calls = 0;
        var summary = Bench.Run(cases, _ => new GrayImage([0], 1, 1), _ =>
        {
            calls++;
            return new Outcome(true, "ABC1D23", 1, ["ABC1D23"]);
        }, warmup: 2);

        Assert.Equal(7, calls); // 2 warm-up + 5 measured
        Assert.Equal(5, summary.Images);
        Assert.Equal(1.0, summary.Accuracy);
    }
}

public class ImageLoaderTests
{
    [Theory]
    [InlineData(0, 0, 0, 0)]
    [InlineData(255, 255, 255, 255)]
    [InlineData(255, 0, 0, 76)]   // 0.299 * 255
    [InlineData(0, 255, 0, 150)]  // 0.587 * 255
    [InlineData(0, 0, 255, 29)]   // 0.114 * 255
    public void Luma_matches_opencv_rgb2gray(byte r, byte g, byte b, byte expected)
    {
        Assert.Equal(expected, ImageLoader.Luma(r, g, b));
    }

    [Fact]
    public void Round_trips_a_png_through_skia_to_gray()
    {
        var path = Path.Combine(Path.GetTempPath(), $"emplaca-{Guid.NewGuid():N}.png");
        try
        {
            using (var bitmap = new SkiaSharp.SKBitmap(4, 2))
            {
                bitmap.Erase(new SkiaSharp.SKColor(255, 0, 0));
                bitmap.SetPixel(3, 1, new SkiaSharp.SKColor(255, 255, 255));
                using var image = SkiaSharp.SKImage.FromBitmap(bitmap);
                using var data = image.Encode(SkiaSharp.SKEncodedImageFormat.Png, 100);
                File.WriteAllBytes(path, data.ToArray());
            }

            var gray = ImageLoader.Load(path);

            Assert.Equal((4, 2), (gray.Width, gray.Height));
            Assert.Equal(76, gray.Pixels[0]);
            Assert.Equal(255, gray.Pixels[7]);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void Undecodable_file_is_an_error_not_a_crash()
    {
        var path = Path.GetTempFileName();
        try
        {
            File.WriteAllText(path, "not an image");
            Assert.Throws<InvalidDataException>(() => ImageLoader.Load(path));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void Locate_prefers_an_explicit_directory_and_reports_missing_files()
    {
        var dir = Directory.CreateTempSubdirectory().FullName;
        try
        {
            File.WriteAllText(Path.Combine(dir, "recognizer.onnx"), "x");

            Assert.Equal(Path.Combine(dir, "recognizer.onnx"), Engine.Locate("recognizer.onnx", dir));
            Assert.Throws<FileNotFoundException>(() => Engine.Locate("detector.onnx", dir));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }
}

public class TrackBenchTests
{
    private static PlateReading Reading(string text, float x, float confidence = 0.95f, float charConfidence = 0.97f,
        params (int Position, char Alternative, float P)[] doubts)
    {
        var positions = new CharDistribution[text.Length];
        for (var k = 0; k < text.Length; k++)
        {
            var p = new float[PlateAlphabet.Size];
            Array.Fill(p, (1f - charConfidence) / (PlateAlphabet.Size - 1));
            p[PlateAlphabet.IndexOf(text[k])] = charConfidence;
            foreach (var (position, alternative, alternativeP) in doubts.Where(d => d.Position == k))
            {
                p[PlateAlphabet.IndexOf(alternative)] = alternativeP;
                p[PlateAlphabet.IndexOf(text[k])] = charConfidence - alternativeP;
            }
            positions[k] = CharDistribution.FromProbabilities(p);
        }
        return new PlateReading(new PlateDetection(x, 100, 100, 32, confidence), new PlateDecoder().Decode(positions), positions);
    }

    private static IReadOnlyList<PlateReading> Frame(PlateReading reading) => [reading];

    [Fact]
    public void Voting_recovers_a_vehicle_whose_single_frames_are_mostly_wrong()
    {
        // The plate is ABC1D23; two frames are unsure between B and D (D slightly ahead), one is sure.
        var truth = "ABC1D23";
        var sequence = new Sequence(truth,
        [
            Frame(Reading("ADC1D23", 100, doubts: (1, 'B', 0.4f))),
            Frame(Reading("ADC1D23", 108, doubts: (1, 'B', 0.4f))),
            Frame(Reading("ABC1D23", 116)),
        ]);

        var summary = TrackBench.Evaluate([sequence], new TrackerOptions());

        Assert.Equal(1, summary.Sequences);
        Assert.Equal(3, summary.Frames);
        Assert.Equal(1.0 / 3, summary.SingleFrameAccuracy, precision: 5);
        Assert.Equal(1.0, summary.LastFrameAccuracy);
        Assert.Equal(1.0, summary.VotedAccuracy);
        Assert.Equal(1.0, summary.TracksPerSequence);
    }

    [Fact]
    public void Grouped_mode_fuses_frames_whose_boxes_do_not_follow_each_other()
    {
        // Three cameras at one gate: the boxes are in unrelated places, so a tracker cannot link them, but the event is given.
        var sequence = new Sequence("ABC1D23",
        [
            Frame(Reading("ADC1D23", 100, doubts: (1, 'B', 0.4f))),   // unsure between B and D, D ahead
            Frame(Reading("ADC1D23", 900, doubts: (1, 'B', 0.4f))),
            Frame(Reading("ABC1D23", 500)),                           // sure
        ]);

        var grouped = TrackBench.Evaluate([sequence], new TrackerOptions(), grouped: true);
        var tracked = TrackBench.Evaluate([sequence], new TrackerOptions());

        Assert.Equal(1.0, grouped.VotedAccuracy);
        Assert.Equal(1.0, grouped.TracksPerSequence);
        Assert.True(tracked.TracksPerSequence > 1.0); // the tracker alone fragments this event into one track per camera
    }

    [Fact]
    public void Grouped_mode_confirms_once_the_fused_reading_is_sure_enough_and_ignores_frames_without_readings()
    {
        var sequence = new Sequence("ABC1D23",
        [
            [],
            Frame(Reading("ABC1D23", 100, charConfidence: 0.995f)),
            Frame(Reading("ABC1D23", 900, charConfidence: 0.995f)),
        ]);

        var summary = TrackBench.Evaluate([sequence], new TrackerOptions(), grouped: true);

        Assert.Equal(1.0, summary.ConfirmedRate);
        Assert.Equal(1.0, summary.ConfirmedAccuracy);
        Assert.Equal(3, summary.MedianFramesToConfirm); // two frames with readings are needed, the second one is the third frame
    }

    [Fact]
    public void Confirmation_is_reported_with_its_accuracy_and_latency()
    {
        var good = new Sequence("ABC1D23", [Frame(Reading("ABC1D23", 100, charConfidence: 0.995f)), Frame(Reading("ABC1D23", 110, charConfidence: 0.995f)), Frame(Reading("ABC1D23", 120, charConfidence: 0.995f))]);
        var wrong = new Sequence("ABC1D23", [Frame(Reading("XYZ9K87", 100, charConfidence: 0.995f)), Frame(Reading("XYZ9K87", 110, charConfidence: 0.995f)), Frame(Reading("XYZ9K87", 120, charConfidence: 0.995f))]);

        var summary = TrackBench.Evaluate([good, wrong], new TrackerOptions());

        Assert.Equal(1.0, summary.ConfirmedRate);
        Assert.Equal(0.5, summary.ConfirmedAccuracy);
        Assert.Equal(2, summary.MedianFramesToConfirm); // two agreeing frames are enough
        Assert.Equal(1, summary.MedianFramesToFirstConfident); // a single confident frame already crosses 0.9
        Assert.Equal(0.5, summary.FirstConfidentAccuracy);
    }

    [Fact]
    public void A_vehicle_with_no_detections_counts_as_wrong_and_unconfirmed()
    {
        var summary = TrackBench.Evaluate([new Sequence("ABC1D23", [[], [], []])], new TrackerOptions());

        Assert.Equal(0, summary.VotedAccuracy);
        Assert.Equal(0, summary.ConfirmedRate);
        Assert.Equal(0, summary.TracksPerSequence);
    }

    [Theory]
    [InlineData(new int[0], 0)]
    [InlineData(new[] { 3 }, 3)]
    [InlineData(new[] { 1, 5, 2 }, 2)]
    [InlineData(new[] { 1, 2, 3, 4 }, 2.5)]
    public void Median_of_frame_counts(int[] values, double expected)
    {
        Assert.Equal(expected, TrackBench.Median([.. values]));
    }

    [Fact]
    public void Labels_with_sequence_and_frame_columns_are_read()
    {
        var csv = Path.GetTempFileName();
        try
        {
            File.WriteAllLines(csv, ["image_path,plate_text,sequence,frame", "a.png,ABC1D23,4,2", "b.png,ABC1D23,4,3"]);

            var cases = Bench.LoadLabels(csv);

            Assert.Equal([(4, 2), (4, 3)], cases.Select(c => (c.Sequence, c.Frame)));
        }
        finally
        {
            File.Delete(csv);
        }
    }
}

public class FrameMaskTests
{
    private static GrayImage Frame(int w, int h) => new(Enumerable.Repeat((byte)200, w * h).ToArray(), w, h);

    [Fact]
    public void Blanks_the_top_rows_of_frames_of_the_matching_width_only()
    {
        var mask = FrameMask.Parse("100:3")!;

        var masked = mask.Apply(Frame(100, 10));
        var other = mask.Apply(Frame(120, 10));

        Assert.All(masked.Pixels.Take(300), p => Assert.Equal(0, p));
        Assert.All(masked.Pixels.Skip(300), p => Assert.Equal(200, p));
        Assert.All(other.Pixels, p => Assert.Equal(200, p)); // a 1080p camera without the header is left alone
    }

    [Fact]
    public void Does_not_modify_the_original_frame()
    {
        var frame = Frame(100, 10);

        FrameMask.Parse("100:3")!.Apply(frame);

        Assert.All(frame.Pixels, p => Assert.Equal(200, p));
    }

    [Fact]
    public void More_rows_than_the_frame_has_blanks_the_whole_frame()
    {
        var masked = new FrameMask(10, 50).Apply(Frame(10, 4));

        Assert.All(masked.Pixels, p => Assert.Equal(0, p));
    }

    [Fact]
    public void A_list_masks_each_width_with_its_own_rows()
    {
        var mask = FrameMask.Parse("100:3, 120:5")!;

        var a = mask.Apply(Frame(100, 10));
        var b = mask.Apply(Frame(120, 10));
        var c = mask.Apply(Frame(140, 10));

        Assert.Equal(300, a.Pixels.Count(p => p == 0));
        Assert.Equal(600, b.Pixels.Count(p => p == 0));
        Assert.All(c.Pixels, p => Assert.Equal(200, p));
    }

    [Theory]
    [InlineData("1280")]
    [InlineData("a:b")]
    [InlineData("0:48")]
    [InlineData("1280:-1")]
    [InlineData("1280:48,")]
    [InlineData("1280:48,1280:40")]
    public void Bad_values_are_usage_errors(string text)
    {
        Assert.Throws<UsageException>(() => FrameMask.Parse(text));
    }

    [Fact]
    public void No_option_means_no_mask()
    {
        Assert.Null(FrameMask.Parse(null));
    }
}
