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
| `V` | Cycle garden view → top-down follow view → worm's-eye first-person view → garden view |
| `SPACE` | Jump |
| `F` | Launch a firework from the worm |
| Left mouse click | Launch a firework at the clicked ground position |
| `P` | Switch projection (original garden view) |
| `Q` / `E` | Orbit camera left / right (garden) or turn left / right (first-person) |
| `PAGE UP` / `PAGE DOWN` | Raise / lower the camera (garden view) |
| Mouse wheel | Zoom in / out (garden view) |
| `C` | Reset the garden camera or re-align first-person toward an open passage |
| `R` | Restart the game and reset score |
| `1` / `2` / `3` / `4` | FAST / BALANCED / HIGH / NATIVE quality |
| `F5` | Cycle quality modes |
| `ESC` | Exit |

## Visual quality

The game uses a stylized, low-poly fairytale art direction rather than photorealistic assets. The latest visual pass increases the internal framebuffer resolution, uses denser rounded meshes for the worm and scenery, applies bilinear filtering to repeating textures, and uses softer, less noisy grass and larger stone blocks. The default quality is **BALANCED** (480 framebuffer pixels high). Use `1` for FAST (360 px), `3` for HIGH (640 px), or `4` for NATIVE (the current window resolution). `2` selects BALANCED. Higher modes render more pixels and can reduce frame rate because the renderer is CPU-based; the static garden is cached, but moving objects are rendered each frame. The first-person view uses a separate resolution budget: FAST (200 px high), BALANCED (240 px), HIGH (280 px), and NATIVE (up to 320 px). This keeps the moving-camera render more practical while allowing the quality hotkeys to trade performance for clarity.

## Game rules

Collect all four apples (three red apples worth 50 points each and one gold apple worth 100 points), then reach the finish. Touching the finish before collecting all apples no longer moves the worm; it simply displays a reminder. Water hazards and birds return the worm to the start when a collision occurs. Jumping can clear water hazards. Press `T` to teleport to a random safe cell away from the current position, water, uncollected apples, and nearby birds. Press `V` to cycle through three views: the original garden orbit camera, a scrolling top-down follow view, and a worm's-eye first-person view. Pressing `V` again returns to the garden view. The overhead view is world-aligned and uses a cached full-maze render to remain responsive. The first-person camera sits at the worm's eye height, follows its facing direction, and uses `Q` / `E` to turn; `WASD` / arrow keys move relative to that facing direction. Its live minimap draws the actual maze walls, the worm in mint, moving birds in red, remaining apples in yellow, and water hazards in cyan. The first-person camera has a slight downward pitch so the 3D puddles are visible ahead and can be jumped over with Space. On entry, the first-person view automatically faces an available passage rather than a closed wall. The moving first-person renderer uses a 200–320-pixel internal height depending on the selected quality and skips outer garden props and cloud work that are not useful from inside the labyrinth. Garden orbit/height/zoom controls apply to the original garden view. The maze and its game objects are regenerated on each completed level; score carries forward between levels. Restart resets the score and level.

## Project structure

- `config.py`: maze and world dimensions, movement, jumping, and hazard constants.
- `world/`: maze generation and conversion of maze walls into 3D boxes.
- `graphics/`: vectors, model transforms, meshes, camera/projection, rasterization, lighting, procedural textures, 3D gameplay objects, the fairytale landscape, the cached top-down follow-camera renderer, and first-person camera helpers.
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


## Frame rate and 3D geometry

The game loop targets up to 120 FPS (`TARGET_FPS` in `maze_preview.py`). This is a frame-rate cap, not a guarantee: actual performance depends on CPU load, selected render quality, and display refresh rate. Use FAST or BALANCED if the software renderer cannot maintain the desired frame rate. Gameplay objects and landscape props are rendered as 3D triangle meshes with depth buffering; they are not billboard/impostor sprites. The small circles used for particle effects and the 2D HUD are screen-space effects/UI, not substitutes for 3D game objects.

## Recent polish and performance updates

- The three standard apples are now red; the special apple remains gold.
- Five tiny, animated star-shaped 3D meshes orbit the gold apple. They are depth-tested world geometry, not billboard sprites.
- Reaching the finish after collecting all four apples now pauses the completed level and shows a congratulations screen. Click **NEXT LEVEL**, or press **Enter** / **Space**, to generate the next maze. The total score is preserved. The finished 3D frame is cached behind this screen instead of being rasterized repeatedly.
- Dynamic objects use lighter low-polygon spheres, small 3D cube meshes for tiny stems/leaves/wings, and a streamlined per-object transform path. This reduces CPU-side triangle and array work without replacing real 3D models with impostors.
- The game loop remains capped at 120 FPS. Actual FPS depends on your laptop, selected quality mode, and the amount of visible geometry; use **1 (FAST)** for the smoothest performance or **2 (BALANCED)** for a sharper image.
- `V` now cycles through garden, top-down follow, and worm's-eye first-person views. The first-person camera follows the worm's heading; `Q` / `E` turn it, and its minimap tracks the player, birds, and remaining apples.
- First-person rendering reuses the current level's wall-box geometry, culls walls and objects outside the view, skips the outer landscape and cloud background work, and avoids drawing the worm model from inside its own head. To keep the moving camera responsive, its maze walls use flat-shaded 3D triangles rather than texture sampling; the walls, floor, and gameplay objects still use real 3D geometry and the depth buffer.

