# Worm's Garden Adventure 3D

A Python/Pygame 3D labyrinth game developed for the Computer Graphics Programming course. The current presentation uses a whimsical fairytale-garden style: twilight sky, lush meadow floor, contrasting stone walls, low-poly trees, bushes, wildflowers, mushrooms, rocks, and crystals. The project keeps the original 2D game in `Start2Dto3D.py` as the preserved source/reference implementation and builds the 3D version in separate modules.

## Run the game

Python 3.12 is recommended (the automated test suite also passed under Python 3.13):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python maze_preview.py
```

Run commands from the project root (the folder containing `maze_preview.py`). Texture loading also resolves from the project root, so running the game from another working directory is supported.

## Controls

| Key | Action |
|---|---|
| `W`, `A`, `S`, `D` or arrow keys | Move relative to the active camera view |
| `T` | Teleport to a random safe, distant cell inside the maze |
| `V` | Toggle the top-down follow camera and the original orbit camera |
| `SPACE` | Jump |
| `F` | Launch a firework from the worm |
| Left mouse click | Launch a firework at the clicked ground position |
| `P` | Switch projection (original garden view) |
| `Q` / `E` | Orbit the camera left / right (garden view) |
| `PAGE UP` / `PAGE DOWN` | Raise / lower the camera (garden view) |
| Mouse wheel | Zoom in / out (garden view) |
| `C` | Reset the camera |
| `R` | Restart the game and reset score |
| `1` / `2` / `3` / `4` | FAST / BALANCED / HIGH / NATIVE quality |
| `F5` | Cycle quality modes |
| `ESC` | Exit |

## Game rules

Collect all four apples (three silver apples worth 50 points each and one gold apple worth 100 points), then reach the finish. Touching the finish before collecting all apples no longer moves the worm; it simply displays a reminder. Water hazards and birds return the worm to the start when a collision occurs. Jumping can clear water hazards. Press `T` to teleport to a random safe cell away from the current position, water, uncollected apples, and nearby birds. Press `V` to switch to a scrolling top-down follow view; press it again to restore the orbit camera. The overhead view is world-aligned and uses a cached full-maze render to remain responsive. Its viewport follows the worm and keeps the character centered where the outer garden margin allows. Camera orbit/height/zoom controls apply to the original garden view; use `V` to switch back before using them. The maze and its game objects are regenerated on each completed level; score carries forward between levels. Restart resets the score and level.

## Project structure

- `config.py`: maze and world dimensions, movement, jumping, and hazard constants.
- `world/`: maze generation and conversion of maze walls into 3D boxes.
- `graphics/`: vectors, model transforms, meshes, camera/projection, rasterization, lighting, procedural textures, 3D gameplay objects, the fairytale landscape, and the cached top-down follow-camera renderer.
- `physics/`: horizontal movement, wall collision, jumping, and hazard collisions.
- `game/`: game state, collectibles, birds, hazards, and level progression.
- `maze_preview.py`: interactive Pygame game loop, camera controls, HUD, and particle effects.
- `tests/`: unit and renderer-integration tests.
- `tests/benchmark_m11.py`: reproducible static-maze renderer benchmark.
- `Start2Dto3D.py`: original 2D implementation, preserved without modification.

## Tests

From the project root:

```powershell
python -m unittest discover -s tests -v
```

The pure geometry, physics, state, and renderer integration tests do not require opening a Pygame window. Pygame is required to launch the interactive game.

## Renderer benchmark

Run a render-only benchmark from the project root, for example:

```powershell
python -m tests.benchmark_m11 FAST --samples 3
python -m tests.benchmark_m11 BALANCED --samples 3
```

The benchmark writes measurements to `m11_performance.csv` in the current folder. Results are hardware-dependent; do not treat render-only timing as total gameplay FPS.

## Assets and submission evidence

The grass and stone textures are generated procedurally by `graphics/textures.py`. Trees, bushes, flowers, mushrooms, rocks, and crystals are also procedural low-polygon meshes. No external model or image assets are needed. The spawn-side perimeter wall is closed to keep the worm inside the labyrinth; the finish-side exit remains open. Course submission evidence (report, screenshots, and a recorded demonstration) is separate from this source-code folder and should be captured from the final run on the target machine.
