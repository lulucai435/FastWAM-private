"""Read first and last episodes, including one video frame per camera."""
from pathlib import Path
import json
import sys
import av
import pyarrow.parquet as pq


def check(root):
    meta = json.loads((root / "meta/info.json").read_text())
    cams = [k for k, v in meta['features'].items() if v.get('dtype') == 'video']
    if len(cams) != 3 or meta['total_episodes'] <= 0:
        raise ValueError("Expected three cameras and nonempty episodes")
    for index in (0, meta["total_episodes"] - 1):
        args = dict(episode_chunk=index // meta["chunks_size"], episode_index=index)
        data = pq.read_table(root / meta['data_path'].format(**args))
        if not len(data) or 'action' not in data.column_names:
            raise ValueError(f'Invalid actions for episode {index}')
        for cam in cams:
            with av.open(str(root / meta['video_path'].format(video_key=cam, **args))) as video:
                frame = next(video.decode(video=0))
                if frame.width <= 0 or frame.height <= 0:
                    raise ValueError(f"Invalid video {index} {cam}")
        print(f"Episode {index}: {len(data)} rows, {len(cams)} cameras readable")
    print(f"RoboTwin dataset: {meta['total_episodes']} episodes, {meta['total_frames']} frames")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
