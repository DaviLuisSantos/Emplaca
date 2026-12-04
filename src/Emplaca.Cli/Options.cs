namespace Emplaca.Cli;

/// <summary>Raised for bad command lines; <c>Program</c> prints the message and the usage text.</summary>
internal sealed class UsageException(string message) : Exception(message);

/// <summary>Minimal option parser: <c>--name value</c> pairs, boolean <c>--flag</c>s and positional arguments.</summary>
internal sealed class Options
{
    private readonly Dictionary<string, string?> _values = new(StringComparer.Ordinal);
    private readonly HashSet<string> _used = [];

    private Options(List<string> positional) => Positional = positional;

    /// <summary>Arguments that are not options, in order.</summary>
    public List<string> Positional { get; }

    /// <summary>Parses <paramref name="args"/>; <paramref name="flags"/> lists the options that take no value.</summary>
    public static Options Parse(IEnumerable<string> args, params string[] flags)
    {
        var options = new Options([]);
        var queue = new Queue<string>(args);
        while (queue.Count > 0)
        {
            var arg = queue.Dequeue();
            if (!arg.StartsWith("--", StringComparison.Ordinal))
            {
                options.Positional.Add(arg);
                continue;
            }

            var name = arg[2..];
            if (flags.Contains(name))
            {
                options._values[name] = null;
            }
            else if (queue.Count > 0)
            {
                options._values[name] = queue.Dequeue();
            }
            else
            {
                throw new UsageException($"Option --{name} needs a value.");
            }
        }
        return options;
    }

    public bool Flag(string name)
    {
        _used.Add(name);
        return _values.ContainsKey(name);
    }

    public string? Get(string name)
    {
        _used.Add(name);
        return _values.GetValueOrDefault(name);
    }

    public float GetFloat(string name, float fallback)
    {
        var text = Get(name);
        if (text is null) return fallback;
        return float.TryParse(text, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var v)
            ? v
            : throw new UsageException($"--{name} expects a number, got '{text}'.");
    }

    public int GetInt(string name, int fallback)
    {
        var text = Get(name);
        if (text is null) return fallback;
        return int.TryParse(text, System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out var v)
            ? v
            : throw new UsageException($"--{name} expects an integer, got '{text}'.");
    }

    /// <summary>Throws when an option was given that no code asked for (typos should not be silently ignored).</summary>
    public void EnsureAllUsed()
    {
        var unknown = _values.Keys.FirstOrDefault(k => !_used.Contains(k));
        if (unknown is not null) throw new UsageException($"Unknown option --{unknown}.");
    }
}
