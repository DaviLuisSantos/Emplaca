using System.Globalization;
using System.Text.Json;
using Emplaca.Cli;
using Emplaca.Core;
using Emplaca.Tracking;

const string Usage = """
    emplaca — Brazilian license plate reader

    Usage:
      emplaca read  <image|folder>... [--crop] [--json] [model options]
      emplaca bench <labels.csv>      [--crop] [--limit N] [--json] [model options]
      emplaca bench <labels.csv> --tracks [--group] [tracking options]
      emplaca track <image|folder>... [--whitelist plates.txt] [tracking options] [model options]

    read   Finds the plates in each image and prints them. With --crop the images are taken to be
           already-cropped plates (the detector is not used).
    bench  Reads every image listed in labels.csv (columns image_path, plate_text — the format written by
           `python -m placa_synth generate`) and reports accuracy and speed. With --crop only the recognizer runs.

    track  Treats the images, in order, as consecutive frames of one camera: follows each vehicle's plate, fuses its readings
           (multi-frame voting) and prints the moment a plate is confirmed and the final reading of every vehicle.
           --whitelist takes a text file with one registered plate per line.
    bench --tracks  labels.csv also needs `sequence` and `frame` columns (`python -m placa_synth sequences`). Compares
           single-frame reading with multi-frame voting on the same vehicles. With --group the frames of a sequence are
           one vehicle seen by several cameras (no tracking): their readings are fused as given.

    Tracking options:
          --confirm <p>           joint probability needed to confirm a plate (default 0.9)
          --min-frames <n>        frames needed before confirming (default 2)
          --max-missed <n>        frames without the plate before its track ends (default 5)
          --conf-exp <x>          weight each frame by its reading's own probability to this power (default 2; 0 = equal weights)
      --cap <x>               cap on the total evidence weight when fusing frames (default 3)
          --ratio <x>             largest likelihood ratio one frame may impose on a character (default 1000)

    Model options:
          --models <dir>          folder with recognizer.onnx and detector.onnx (default: nearest models/ folder)
          --recognizer <file>     recognizer model, overrides --models
          --detector <file>       detector model, overrides --models
          --mask-header <W>:<R>[,<W>:<R>...]  blank the top R rows of frames W pixels wide before detecting (for cameras that burn the
                              plate text into the frame, e.g. 1280:48,1920:64)
      --threads <n>           CPU threads per model (default: automatic); 1 or 2 shows the speed on a small device
      --min-confidence <x>    minimum detector score to read a box (default 0.3)
      --detector-min-score <x> lowest peak the detector reports at all (default 0.1; lower it to look for weak detections)
          --max-plates <n>        plates read per frame (default 4)
      --tile <px>             look for small plates in overlapping tiles of this width (height = width / 1.6, e.g. 640),
                              but only in frames where the whole-frame pass found no confident reading (a fallback)
      --tile-roi <x1,y1,x2,y2> place the tiles only in this part of the frame (where one camera sees plates); faster
      --tile-always           run the tiles on every frame (slower; finds plates next to one the first pass already read)
      --fallback-below <p>    with --tile: the first pass counts as confident from this reading probability (default 0.5)
    """;

try
{
    if (args.Length == 0 || args[0] is "-h" or "--help" or "help")
    {
        Console.WriteLine(Usage);
        return args.Length == 0 ? 1 : 0;
    }

    var rest = args.Skip(1);
    return args[0] switch
    {
        "read" => Read(Options.Parse(rest, "crop", "json", "tile-always")),
        "bench" => RunBench(Options.Parse(rest, "crop", "json", "tracks", "group", "tile-always")),
        "track" => RunTrack(Options.Parse(rest, "tile-always")),
        _ => throw new UsageException($"Unknown command '{args[0]}'."),
    };
}
catch (UsageException e)
{
    Console.Error.WriteLine($"error: {e.Message}\n\n{Usage}");
    return 1;
}
catch (Exception e) when (e is IOException or InvalidDataException or InvalidOperationException)
{
    Console.Error.WriteLine($"error: {e.Message}");
    return 2;
}

static int Read(Options options)
{
    var crop = options.Flag("crop");
    var json = options.Flag("json");
    using var engine = Engine.Load(options, needDetector: !crop);
    options.EnsureAllUsed();

    var files = options.Positional.SelectMany(ExpandImages).ToList();
    if (files.Count == 0) throw new UsageException("No images given.");

    foreach (var file in files)
    {
        var image = engine.LoadFrame(file);
        var readings = crop ? [ReadCrop(engine, image)] : engine.Pipeline!.Process(image);
        if (json) PrintJson(file, readings);
        else PrintText(file, readings);
    }
    return 0;
}

static PlateReading ReadCrop(Engine engine, GrayImage image) =>
    new(new PlateDetection(0, 0, image.Width, image.Height, 1f), engine.Reader.Read(image));

static IEnumerable<string> ExpandImages(string path)
{
    if (Directory.Exists(path)) return Directory.EnumerateFiles(path).Where(ImageLoader.IsImage).Order(StringComparer.OrdinalIgnoreCase);
    return File.Exists(path) ? [path] : throw new FileNotFoundException($"'{path}' not found.");
}

static void PrintText(string file, IReadOnlyList<PlateReading> readings)
{
    if (readings.Count == 0)
    {
        Console.WriteLine($"{file}\t(no plate found)");
        return;
    }

    foreach (var r in readings)
    {
        var d = r.Detection;
        var box = $"[{d.X:0},{d.Y:0} {d.Width:0}x{d.Height:0}]";
        var text = r.Reading.Best is { } best
            ? $"{best.Plate.Value}\t{best.Plate.Format}\tp={best.JointProbability.ToString("0.000", CultureInfo.InvariantCulture)}"
            : $"(unreadable: {r.Reading.Status})";
        Console.WriteLine($"{file}\t{text}\tdet={d.Confidence.ToString("0.00", CultureInfo.InvariantCulture)}\t{box}");
    }
}

static void PrintJson(string file, IReadOnlyList<PlateReading> readings)
{
    var plates = readings.Select(r => new
    {
        plate = r.Reading.Best?.Plate.Value,
        format = r.Reading.Best?.Plate.Format.ToString(),
        probability = r.Reading.Best?.JointProbability,
        status = r.Reading.Status.ToString(),
        detection = r.Detection.Confidence,
        box = new { x = r.Detection.X, y = r.Detection.Y, width = r.Detection.Width, height = r.Detection.Height },
    });
    Console.WriteLine(JsonSerializer.Serialize(new { file, plates }));
}

static TrackerOptions TrackerOptionsFrom(Options options)
{
    var defaults = new TrackerOptions();
    return defaults with
    {
        ConfirmProbability = options.GetFloat("confirm", (float)defaults.ConfirmProbability),
        MinFramesToConfirm = options.GetInt("min-frames", defaults.MinFramesToConfirm),
        MaxMissedFrames = options.GetInt("max-missed", defaults.MaxMissedFrames),
        ConfidenceExponent = options.GetFloat("conf-exp", defaults.ConfidenceExponent),
        Voting = new VotingOptions
        {
            MaxEffectiveFrames = options.GetFloat("cap", defaults.Voting.MaxEffectiveFrames),
            MaxLikelihoodRatio = options.GetFloat("ratio", defaults.Voting.MaxLikelihoodRatio),
        },
    };
}

static int RunTrack(Options options)
{
    var whitelistPath = options.Get("whitelist");
    var trackerOptions = TrackerOptionsFrom(options);
    using var engine = Engine.Load(options, needDetector: true);
    options.EnsureAllUsed();

    var files = options.Positional.SelectMany(ExpandImages).ToList();
    if (files.Count == 0) throw new UsageException("No images given.");
    PlateWhitelist? whitelist = null;
    if (whitelistPath is not null)
    {
        try
        {
            whitelist = new PlateWhitelist(File.ReadLines(whitelistPath).Select(l => l.Trim()).Where(l => l.Length > 0 && !l.StartsWith('#')));
        }
        catch (FormatException e)
        {
            throw new InvalidDataException($"Bad whitelist '{whitelistPath}': {e.Message}");
        }
    }

    var tracker = new PlateTracker(trackerOptions);
    for (var f = 0; f < files.Count; f++)
    {
        var update = tracker.Update(engine.Pipeline!.Process(engine.LoadFrame(files[f])));
        foreach (var track in update.Confirmed) Console.WriteLine($"frame {f + 1}	CONFIRMED	{DescribeTrack(track, whitelist)}");
        foreach (var track in update.Finished) Console.WriteLine($"frame {f + 1}	ENDED    	{DescribeTrack(track, whitelist)}");
    }
    foreach (var track in tracker.Flush()) Console.WriteLine($"end	ENDED    	{DescribeTrack(track, whitelist)}");
    return 0;
}

static string DescribeTrack(TrackedPlate track, PlateWhitelist? whitelist)
{
    var inv = CultureInfo.InvariantCulture;
    var text = track.Plate is { } plate
        ? $"{plate.Value}	{plate.Format}	p={track.Probability.ToString("0.000", inv)}"
        : "(unreadable)";
    var line = $"#{track.Id}	{text}	frames={track.FramesSeen}";
    if (whitelist is not null && track.Plate is { } read && whitelist.Find(read, 1, track.Distributions) is { } match)
    {
        line += $"	whitelist={match.Registered.Value} distance={match.Distance}{(match.IsUnique ? "" : " (ambiguous)")}";
    }
    return line;
}

static int RunTrackBench(Options options)
{
    var json = options.Flag("json");
    var group = options.Flag("group");
    var limit = options.GetInt("limit", 0);
    var trackerOptions = TrackerOptionsFrom(options);
    using var engine = Engine.Load(options, needDetector: true);
    options.EnsureAllUsed();

    if (options.Positional.Count != 1) throw new UsageException("bench takes exactly one labels.csv.");
    var cases = Bench.LoadLabels(options.Positional[0], limit);
    if (cases.Any(c => c.Sequence < 0)) throw new InvalidDataException("--tracks needs a 'sequence' column in the labels file.");

    var sequences = cases.GroupBy(c => c.Sequence).OrderBy(g => g.Key)
        .Select(g => new Sequence(g.First().Truth,
            [.. g.OrderBy(c => c.Frame).Select(c => engine.Pipeline!.Process(engine.LoadFrame(c.Path)))]))
        .ToList();

    var summary = TrackBench.Evaluate(sequences, trackerOptions, group);
    if (json) Console.WriteLine(JsonSerializer.Serialize(summary));
    else PrintTrackSummary(summary);
    return 0;
}

static void PrintTrackSummary(TrackSummary s)
{
    var inv = CultureInfo.InvariantCulture;
    Console.WriteLine($"vehicles                       {s.Sequences} ({s.Frames} frames)");
    Console.WriteLine($"one frame, any frame           {s.SingleFrameAccuracy.ToString("P1", inv)}");
    Console.WriteLine($"one frame, the last (largest)  {s.LastFrameAccuracy.ToString("P1", inv)}");
    Console.WriteLine($"one frame, the most confident  {s.MostConfidentFrameAccuracy.ToString("P1", inv)}");
    Console.WriteLine($"some frame reads it right      {s.AnyFrameCorrect.ToString("P1", inv)}   (the ceiling for any fusion)");
    Console.WriteLine($"multi-frame vote               {s.VotedAccuracy.ToString("P1", inv)}");
    Console.WriteLine($"tracks per vehicle             {s.TracksPerSequence.ToString("0.00", inv)}   (1.00 = no fragmentation)");
    Console.WriteLine();
    Console.WriteLine("deciding during the approach     decided   correct   frames (median)");
    Console.WriteLine($"first single frame, confident    {s.FirstConfidentRate.ToString("P1", inv),7}   {s.FirstConfidentAccuracy.ToString("P1", inv),7}   {s.MedianFramesToFirstConfident.ToString("0.#", inv),5}");
    Console.WriteLine($"multi-frame confirmation         {s.ConfirmedRate.ToString("P1", inv),7}   {s.ConfirmedAccuracy.ToString("P1", inv),7}   {s.MedianFramesToConfirm.ToString("0.#", inv),5}");
}

static int RunBench(Options options)
{
    if (options.Flag("tracks")) return RunTrackBench(options);

    var crop = options.Flag("crop");
    var json = options.Flag("json");
    var limit = options.GetInt("limit", 0);
    using var engine = Engine.Load(options, needDetector: !crop);
    options.EnsureAllUsed();

    if (options.Positional.Count != 1) throw new UsageException("bench takes exactly one labels.csv.");
    var cases = Bench.LoadLabels(options.Positional[0], limit);
    if (cases.Count == 0) throw new InvalidDataException("No labeled images found.");

    Func<GrayImage, Outcome> read = crop
        ? image =>
        {
            var best = engine.Reader.Read(image).Best;
            return new Outcome(best is not null, best?.Plate.Value, best?.JointProbability ?? 0, best is null ? [] : [best.Plate.Value]);
        }
        : image =>
        {
            var plates = engine.Pipeline!.Process(image);
            var top = plates.FirstOrDefault(p => p.Plate is not null);
            return new Outcome(plates.Count > 0, top?.Plate?.Value, top?.Reading.Best?.JointProbability ?? 0,
                [.. plates.Where(p => p.Plate is not null).Select(p => p.Plate!.Value.Value)]);
        };

    var summary = Bench.Run(cases, engine.LoadFrame, read);
    if (json) Console.WriteLine(JsonSerializer.Serialize(summary));
    else PrintSummary(summary, crop);
    return 0;
}

static void PrintSummary(BenchSummary s, bool crop)
{
    var inv = CultureInfo.InvariantCulture;
    Console.WriteLine($"images            {s.Images}");
    if (!crop) Console.WriteLine($"plate detected    {s.DetectionRate.ToString("P1", inv)}");
    Console.WriteLine($"exact match       {s.Accuracy.ToString("P1", inv)}  ({s.Correct}/{s.Images})");
    if (!crop) Console.WriteLine($"any plate matches {(s.Images == 0 ? 0 : (double)s.AnyCorrect / s.Images).ToString("P1", inv)}");
    Console.WriteLine($"time per image    mean {s.MeanMs.ToString("0.0", inv)} ms, p95 {s.P95Ms.ToString("0.0", inv)} ms ({s.ImagesPerSecond.ToString("0", inv)} img/s)");
    Console.WriteLine();
    Console.WriteLine("confidence >=   coverage   accuracy of the covered");
    foreach (var row in s.Coverage)
    {
        Console.WriteLine($"{row.MinConfidence.ToString("0.00", inv),13}   {row.Coverage.ToString("P1", inv),8}   {row.Accuracy.ToString("P1", inv),8}");
    }
}
