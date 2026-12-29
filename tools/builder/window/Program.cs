// The builder's window: which games were found and what is missing without the others, where to work and
// where the packages go, one button, and the progress. The work is done by tools/builder/builder.py in
// the Python beside this program; it talks in JSON lines.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows.Forms;

namespace Builder
{
    static class Program
    {
        [STAThread]
        static void Main(string[] args)
        {
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            var window = new Window();
            if (args.Length == 2 && args[0] == "--picture")      // the window as a picture, for a look at it without a desktop
            {
                window.StartPosition = FormStartPosition.Manual;
                window.Location = new Point(-4000, -4000);
                window.Shown += async (s, e) =>
                {
                    await window.Survey();
                    using (var picture = new Bitmap(window.Width, window.Height))
                    {
                        window.DrawToBitmap(picture, new Rectangle(Point.Empty, window.Size));
                        picture.Save(args[1]);
                    }
                    window.Close();
                };
            }
            Application.Run(window);
        }
    }

    // Where Python and the scripts are: beside this program in the download; for a look from the sources,
    // the folders the environment names.
    static class Home
    {
        static readonly string Folder = AppDomain.CurrentDomain.BaseDirectory;
        public static readonly string Python = Environment.GetEnvironmentVariable("JK2MODS_PYTHON") ?? Path.Combine(Folder, "python", "python.exe");
        public static readonly string Scripts = Environment.GetEnvironmentVariable("JK2MODS_BUILDER") ?? Path.Combine(Folder, "tools", "builder");

        public static Process Start(string script, IEnumerable<string> arguments)
        {
            var info = new ProcessStartInfo(Python, string.Join(" ", new[] { "-u", Path.Combine(Scripts, script) }.Concat(arguments).Select(Quote)))
            {
                UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true, RedirectStandardError = true,
                StandardOutputEncoding = Encoding.UTF8, StandardErrorEncoding = Encoding.UTF8,
            };
            info.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
            return Process.Start(info);
        }

        // a trailing backslash would escape the closing quote (D:\)
        static string Quote(string text) => "\"" + text + (text.EndsWith("\\") ? "\\" : "") + "\"";
    }

    class Window : Form
    {
        static readonly Color Back = Color.FromArgb(18, 23, 27), Panel = Color.FromArgb(28, 35, 40), Ink = Color.FromArgb(232, 234, 230),
            Dim = Color.FromArgb(150, 162, 168), Good = Color.FromArgb(112, 200, 160), Bad = Color.FromArgb(230, 150, 90);
        readonly JavaScriptSerializer json = new JavaScriptSerializer { MaxJsonLength = 1 << 24 };
        readonly Dictionary<string, string> chosen = new Dictionary<string, string>();
        readonly FlowLayoutPanel list = new FlowLayoutPanel { FlowDirection = FlowDirection.TopDown, WrapContents = false, AutoScroll = true, Dock = DockStyle.Fill };
        readonly TextBox work = new TextBox(), target = new TextBox();
        readonly Button build = new Button { Text = "Build" }, again = new Button { Text = "Look again" };
        readonly ProgressBar bar = new ProgressBar { Maximum = 1000, Dock = DockStyle.Fill };
        readonly Label stage = new Label { AutoSize = false, Dock = DockStyle.Fill, TextAlign = ContentAlignment.MiddleLeft };
        readonly TableLayoutPanel page = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 1, RowCount = 4 };
        Process running;
        string title = "", failure;
        bool stopped;

        public Window()
        {
            Text = "Crossover Builder for jk2bonsai";
            Font = new Font("Segoe UI", 9.75f);
            AutoScaleMode = AutoScaleMode.Dpi;
            BackColor = Back;
            ForeColor = Ink;
            ClientSize = new Size(820, 760);
            MinimumSize = new Size(700, 560);
            StartPosition = FormStartPosition.CenterScreen;

            page.Padding = new Padding(18, 14, 18, 14);
            page.RowStyles.Add(new RowStyle(SizeType.AutoSize));
            page.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
            page.RowStyles.Add(new RowStyle(SizeType.AutoSize));
            page.RowStyles.Add(new RowStyle(SizeType.AutoSize));
            page.Controls.Add(Words("Builds the character creator, animations, menus and lightsaber for jk2bonsai from the games you own. " +
                "Everything stays on this PC. Do not share the finished packages: they hold files from your games.", Dim, 0), 0, 0);
            page.Controls.Add(list, 0, 1);
            page.Controls.Add(Folders(), 0, 2);
            page.Controls.Add(Buttons(), 0, 3);
            Controls.Add(page);

            work.Text = Path.Combine(Roomiest(), "jk2bonsai-build");
            // the game says where it keeps its packages when it starts this (--base <folder>)
            var given = Environment.GetCommandLineArgs().SkipWhile(a => a != "--base").Skip(1).FirstOrDefault();
            if (!string.IsNullOrEmpty(given)) target.Text = given;
            list.SizeChanged += (s, e) => Fit();
            build.Click += async (s, e) => { if (running == null) await Build(); else Stop(); };
            again.Click += async (s, e) => await Survey();
            if (!Environment.GetCommandLineArgs().Contains("--picture")) Shown += async (s, e) => await Survey();
            FormClosing += (s, e) =>
            {
                if (running == null) return;
                if (MessageBox.Show(this, "The build is still running. Stop it? What is finished is kept, and the next build goes on from there.",
                        Text, MessageBoxButtons.YesNo, MessageBoxIcon.Question) == DialogResult.Yes) Stop();
                else e.Cancel = true;
            };
        }

        static Label Words(string text, Color colour, float larger, FontStyle style = FontStyle.Regular) => new Label
        {
            Text = text, ForeColor = colour, AutoSize = true, Margin = new Padding(0, 1, 0, 3),
            Font = new Font("Segoe UI", 9.75f + larger, style), UseMnemonic = false,
        };

        static Button Plain(Button button)
        {
            button.AutoSize = true;
            button.FlatStyle = FlatStyle.Flat;
            button.FlatAppearance.BorderColor = Color.FromArgb(80, 95, 104);
            button.BackColor = Panel;
            button.ForeColor = Ink;
            button.Padding = new Padding(8, 2, 8, 2);
            return button;
        }

        // the drive with the most free space: the first build needs a lot of it
        static string Roomiest()
        {
            var drive = DriveInfo.GetDrives().Where(d => d.IsReady && d.DriveType == DriveType.Fixed).OrderByDescending(d => d.AvailableFreeSpace).FirstOrDefault();
            return drive == null ? "C:\\" : drive.RootDirectory.FullName;
        }

        Control Folders()
        {
            var grid = new TableLayoutPanel { AutoSize = true, Dock = DockStyle.Fill, ColumnCount = 3, Margin = new Padding(0, 10, 0, 6) };
            grid.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
            grid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
            grid.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
            foreach (var (label, box, ask) in new[] {
                ("Working folder", work, "An empty folder to work in, with 25 GB free"),
                ("Install into", target, "The base folder of your jk2bonsai") })
            {
                box.Dock = DockStyle.Fill;
                box.BackColor = Panel;
                box.ForeColor = Ink;
                box.BorderStyle = BorderStyle.FixedSingle;
                box.Margin = new Padding(8, 6, 8, 4);
                var change = Plain(new Button { Text = "Change..." });
                change.Click += (s, e) => { var folder = Ask(ask, box.Text); if (folder != null) box.Text = folder; };
                var name = Words(label, Dim, 0);
                name.Margin = new Padding(0, 8, 0, 0);
                grid.Controls.Add(name);
                grid.Controls.Add(box);
                grid.Controls.Add(change);
            }
            return grid;
        }

        Control Buttons()
        {
            var grid = new TableLayoutPanel { AutoSize = true, Dock = DockStyle.Fill, ColumnCount = 3 };
            grid.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
            grid.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
            grid.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
            Plain(again);
            Plain(build).BackColor = Color.FromArgb(44, 84, 104);
            build.Enabled = false;
            stage.Height = 26;
            var left = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 1, Height = 52, Margin = new Padding(0, 0, 12, 0) };
            left.RowStyles.Add(new RowStyle(SizeType.Percent, 60));
            left.RowStyles.Add(new RowStyle(SizeType.Percent, 40));
            left.Controls.Add(stage);
            left.Controls.Add(bar);
            grid.Controls.Add(left);
            grid.Controls.Add(again);
            grid.Controls.Add(build);
            again.Anchor = build.Anchor = AnchorStyles.Right;
            return grid;
        }

        string Ask(string what, string from)
        {
            using (var ask = new FolderBrowserDialog { Description = what, SelectedPath = Directory.Exists(from) ? from : "" })
                return ask.ShowDialog(this) == DialogResult.OK ? ask.SelectedPath : null;
        }

        void Fit()
        {
            var width = list.ClientSize.Width - SystemInformation.VerticalScrollBarWidth - 4;
            foreach (Control card in list.Controls)
            {
                card.MinimumSize = card.MaximumSize = new Size(width, 0);
                card.MinimumSize = new Size(width, 0);
                foreach (Control words in card.Controls)
                    if (words is Label) words.MaximumSize = new Size(width - 160, 0);
            }
            page.GetControlFromPosition(0, 0).MaximumSize = new Size(page.ClientSize.Width - 40, 0);
        }

        IEnumerable<string> GameFolders() => chosen.SelectMany(c => new[] { "--" + c.Key, c.Value });

        public async Task Survey()
        {
            again.Enabled = build.Enabled = false;
            stage.Text = "Looking for your games...";
            string text = "", trouble = "";
            try
            {
                using (var child = Home.Start("games.py", new[] { "--json" }.Concat(GameFolders())))
                {
                    var errors = child.StandardError.ReadToEndAsync();
                    text = await child.StandardOutput.ReadToEndAsync();
                    trouble = await errors;
                }
                var answer = json.Deserialize<Dictionary<string, object>>(text);
                var rows = ((System.Collections.IEnumerable)answer["games"]).Cast<Dictionary<string, object>>().ToList();
                if (target.Text == "" && answer["base"] != null) target.Text = (string)answer["base"];
                list.SuspendLayout();
                while (list.Controls.Count > 0) list.Controls[0].Dispose();
                foreach (var row in rows) list.Controls.Add(Card(row));
                list.ResumeLayout();
                Fit();
                var needed = rows.Where(r => (bool)r["required"] && !(bool)r["found"]).Select(r => (string)r["title"]).ToList();
                build.Enabled = needed.Count == 0;
                var missing = rows.Count(r => !(bool)r["found"]);
                stage.Text = needed.Count > 0 ? "Needed first: " + string.Join(" and ", needed)
                    : missing > 0 ? "Ready to build, without what the missing games add." : "Ready to build everything.";
            }
            catch (Exception error)
            {
                stage.Text = "The builder's own files are not complete: unpack the whole download again.";
                MessageBox.Show(this, trouble.Length > 0 ? trouble : error.Message, Text, MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
            again.Enabled = true;
        }

        Control Card(Dictionary<string, object> row)
        {
            bool found = (bool)row["found"], adds = (bool)row["adds"], required = (bool)row["required"];
            var key = (string)row["key"];
            var card = new TableLayoutPanel { AutoSize = true, ColumnCount = 2, BackColor = Panel, Padding = new Padding(12, 8, 10, 8), Margin = new Padding(0, 0, 0, 8) };
            card.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
            card.ColumnStyles.Add(new ColumnStyle(SizeType.AutoSize));
            card.Controls.Add(Words((string)row["title"], Ink, 1.5f, FontStyle.Bold), 0, 0);
            var choose = Plain(new Button { Text = "Choose folder..." });
            choose.Click += async (s, e) =>
            {
                var folder = Ask("Where is " + row["title"] + "?", (string)row["folder"] ?? "");
                if (folder == null) return;
                chosen[key] = folder;
                await Survey();
            };
            card.Controls.Add(choose, 1, 0);
            card.SetRowSpan(choose, 2);
            var state = found ? "Found: " + row["folder"] : (required ? "Needed. " : "Missing. ") + Sentence((string)row["why"]);
            card.Controls.Add(Words(state, found ? Good : Bad, 0), 0, 1);
            var gives = string.Join("\n", ((System.Collections.IEnumerable)row["gives"]).Cast<string>().Select(g => "\u2022 " + g));
            card.Controls.Add(Words((found ? "Adds:\n" : "You will miss:\n") + gives, found ? Dim : Ink, 0), 0, 2);
            var note = found ? (adds ? null : "Adds nothing without " + row["needs_title"] + ".") : (string)row["without"];
            if (!string.IsNullOrEmpty(note)) card.Controls.Add(Words((found ? "" : "Instead: ") + note, found ? Bad : Dim, 0), 0, 3);
            return card;
        }

        static string Sentence(string text) => string.IsNullOrEmpty(text) ? "" : (text[1] == ':' ? text : char.ToUpper(text[0]) + text.Substring(1)) + ".";

        async Task Build()
        {
            if (target.Text.Trim() == "")
            {
                MessageBox.Show(this, "jk2bonsai was not found. Install it first, or choose its base folder.", Text, MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }
            failure = null;
            stopped = false;
            string folder = work.Text.Trim(), last = "";
            Dictionary<string, object> finished = null;
            Busy(true);
            try
            {
                running = Home.Start("builder.py", new[] { "--json", "--work", folder, "--base", target.Text.Trim() }.Concat(GameFolders()));
                var errors = running.StandardError.ReadToEndAsync();
                string line;
                while ((line = await running.StandardOutput.ReadLineAsync()) != null)
                {
                    Dictionary<string, object> what;
                    try { what = json.Deserialize<Dictionary<string, object>>(line); } catch (ArgumentException) { continue; }
                    switch ((string)what["event"])
                    {
                        case "stage":
                            title = (string)what["title"];
                            stage.Text = title + "...";
                            break;
                        case "progress":
                            bar.Value = Math.Max(0, Math.Min(1000, (int)(Convert.ToDouble(what["done"]) * 1000)));
                            var text = (string)what["text"];
                            if (!string.IsNullOrEmpty(text)) stage.Text = title + ": " + text;
                            break;
                        case "waiting":                     // for the player: they may be in another window
                            stage.Text = (string)what["text"];
                            if (WindowState == FormWindowState.Minimized) WindowState = FormWindowState.Normal;
                            Activate();
                            break;
                        case "error": failure = (string)what["text"]; break;
                        case "finished": finished = what; break;
                    }
                }
                last = await errors;
            }
            catch (Exception error) { failure = error.Message; }
            running?.Dispose();
            running = null;
            Busy(false);
            if (finished != null)
            {
                bar.Value = 1000;
                var failed = Convert.ToInt32(finished["failed_parts"]);
                stage.Text = "Done. Start jk2bonsai (again): the character creator is under Setup, Player.";
                MessageBox.Show(this, "The packages are in " + finished["base"] + "." +
                    (failed > 0 ? "\n\n" + failed + " parts could not be built and are left out; build.log in the working folder says which." : "") +
                    "\n\nYou can delete the working folder. Keep it if you want a later build to be quick.", Text, MessageBoxButtons.OK, MessageBoxIcon.Information);
            }
            else if (stopped) stage.Text = "Stopped. The next build goes on from here.";
            else
            {
                stage.Text = "The build stopped at: " + (title == "" ? "the start" : title);
                MessageBox.Show(this, (failure ?? (last == "" ? "The builder ended without saying why." : last)) +
                    "\n\nThe whole record is build.log in the working folder.", Text, MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }

        void Busy(bool busy)
        {
            build.Text = busy ? "Stop" : "Build";
            again.Enabled = list.Enabled = work.Enabled = target.Enabled = !busy;
        }

        // the builder and the scripts it started
        void Stop()
        {
            stopped = true;
            try
            {
                using (var end = Process.Start(new ProcessStartInfo("taskkill", "/T /F /PID " + running.Id) { UseShellExecute = false, CreateNoWindow = true }))
                    end.WaitForExit(5000);
            }
            catch (Exception) { }
        }
    }
}
