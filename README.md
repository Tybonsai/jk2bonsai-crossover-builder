# jk2bonsai Crossover Builder

An add-on that builds the full set of extras for [jk2bonsai](https://github.com/Tybonsai/jk2bonsai) (an engine for *Star
Wars Jedi Knight II: Jedi Outcast* multiplayer) **from games you own and have installed**: a character
creator, movement and weapon animations, a menu theme and a lightsaber.

There are no game files in this repository or in the download. The builder reads your own installs, makes
the packages on your PC and puts them in your jk2bonsai. Nothing is uploaded. **Do not share the finished
packages**: they hold files from your games.

## What you need

- Windows 10 or 11 (64 bit), jk2bonsai 0.11.0 or newer, and 25 GB of free space for the first build.
- These two games, without which nothing can be built:

| Game | What it gives |
| --- | --- |
| Star Wars Jedi Knight II: Jedi Outcast (1.04) | The game itself |
| Star Wars Zero Company | The character creator with every head, hairstyle and outfit, moving cloth and hair, the menu theme, the lightsaber |

- For the full set, these as well. The builder shows which it found, and builds without the others:

| Game | What it gives | Without it |
| --- | --- | --- |
| Star Wars Battlefront II (2017) | Moving in every direction with guns and lightsabers, stances, holding, firing and throwing | Jedi Knight II's own animations with a weapon in the hand |
| Starfield | Running and walking with empty hands | Jedi Knight II's own |
| Star Wars Jedi: Survivor | Running to the side with empty hands (with Starfield) | Starfield's forward run, turned to the side |

Reading Jedi: Survivor from a fresh install has not been tested yet. If it does not work for you, please open an
issue with the end of `build.log` from your working folder; everything else is built without it.

## Use

1. Download the zip from [Releases](../../releases) and unpack it **into your jk2bonsai folder** (the one with
   `jk2bonsai.exe`), so that you get `addons/jk2bonsai-crossover-builder` there.
2. Start jk2bonsai. The main menu now has **ADD-ONS**: open the Crossover Builder there. (Or start
   `jk2bonsai-crossover-builder.exe` yourself.) It lists your games. If one is installed but not found, choose its folder.
3. Choose a working folder with enough space and press **Build**. The first build takes
   about half an hour on a fast PC (8 cores) and longer on others. You can stop: the next build goes on from there.
   If jk2bonsai is still open at the end, the builder asks you to close it.
4. Start jk2bonsai again. The character creator is under Setup, Player.

jk2bonsai updates itself as always, and keeps what you built. If a new version needs the packages built again,
it says so in the main menu, under ADD-ONS.

If you install another of the games later, build again: only what it changes is built. After an update of
a game, build again too if you want what is new in it. If an update changed something the builder relies on,
it stops and says so, and your installed packages stay as they were.

Other players see your character only if they have jk2bonsai and built these packages too. Menu music and
menu sounds stay Jedi Knight II's own.

## Building the builder

The workflow in `.github/workflows` shows every step. To run it from the sources: Python 3.12 with the
libraries in `tools/builder/runtime.txt`, the .NET 10 SDK and a CUE4Parse checkout in `.local/deps`, then
`python tools/builder/builder.py --work <empty folder>`.

## Licence and credits

GPL-2.0 (`LICENSE`), as jk2bonsai and the released Jedi Knight II source it is based on, except the mesh exporter
(`tools/zc-port/export-mesh`), a program of its own under the MIT licence. Models are read
with [CUE4Parse](https://github.com/FabianFG/CUE4Parse) (Apache-2.0) and clips with
[ACL](https://github.com/nfrechette/acl) (MIT); the download also carries Python, NumPy, SciPy, Pillow,
texture2ddecoder, lz4 and zstandard. Their licences are in `licenses` and beside each library.

This is a fan project. It is not made or approved by the makers or publishers of any of these games, whose
names and trademarks are their owners'.
