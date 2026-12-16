"""gxbake intro: clips to .gcvid/.gcpcm and the engine's media/StartupVids.txt."""

import json
import shutil
import subprocess

import pytest

from gxbake import cli
from gxbake.core import build, intro, media

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def clip(path, seconds=1, audio=True):
	cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size=160x120:rate=15:duration={seconds}"]
	if audio:
		cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}", "-shortest"]
	subprocess.run(cmd + [str(path)], check=True)
	return path


def test_names_and_playlist(tmp_path):
	assert intro.clip_name("Studio Logo.v2.MP4") == "studio_logo_v2"
	with pytest.raises(ValueError):
		intro.check_name("Has Space")
	path = intro.write_playlist(tmp_path, ["studio", "engine"])
	assert path.read_text() == "media/studio.avi\nmedia/engine.avi\n"
	assert intro.read_playlist(tmp_path) == ["studio", "engine"]
	with pytest.raises(ValueError):
		intro.write_playlist(tmp_path, [f"c{i}" for i in range(intro.MAX_MOVIES + 1)])
	intro.write_playlist(tmp_path, [])
	assert (tmp_path / "media" / intro.PLAYLIST).read_text() == ""


def test_size_limits(tmp_path):
	src = tmp_path / "a.mp4"
	src.write_bytes(b"")
	with pytest.raises(ValueError):
		intro.build([src], tmp_path, width=640, height=480)
	with pytest.raises(ValueError):
		intro.build([src], tmp_path, width=100, height=240)


@needs_ffmpeg
def test_cli_bakes_in_order(tmp_path, capsys):
	a = clip(tmp_path / "Studio.mp4")
	b = clip(tmp_path / "engine.mkv", audio=False)
	game = tmp_path / "mymod"
	assert cli.main(["intro", str(a), str(b), "-o", str(game), "--json"]) == 0
	res = json.loads(capsys.readouterr().out)
	assert [c["name"] for c in res["clips"]] == ["studio", "engine"]
	m = game / "media"
	assert (m / "StartupVids.txt").read_text() == "media/studio.avi\nmedia/engine.avi\n"
	hdr = media.read_gcvid_header((m / "studio.gcvid").read_bytes())
	assert (hdr["width"], hdr["height"]) == (320, 240)
	assert (m / "studio.gcpcm").read_bytes()[:4] == media.GCPCM_MAGIC
	assert not (m / "engine.gcpcm").exists()

	# --append adds after what is there; a name already listed moves to the end
	c = clip(tmp_path / "title.mp4", audio=False)
	assert cli.main(["intro", str(c), "-o", str(game), "--append", "--name", "outro"]) == 0
	assert intro.read_playlist(game) == ["studio", "engine", "outro"]
	capsys.readouterr()
	assert cli.main(["intro", "-o", str(game), "--list"]) == 0
	listing = capsys.readouterr().out
	assert "1. media/studio.avi  [gcvid, gcpcm]" in listing
	assert "3. media/outro.avi  [gcvid]" in listing
	assert cli.main(["intro", "-o", str(game), "--off"]) == 0
	assert intro.read_playlist(game) == []


@needs_ffmpeg
def test_build_manifest_rule(tmp_path):
	movies = tmp_path / "movies"
	movies.mkdir()
	clip(movies / "b_engine.mp4", audio=False)
	clip(movies / "a_studio.mp4", audio=False)
	(tmp_path / "gxbake.toml").write_text(
		'[build]\noutput = "out"\n\n[[intro]]\ninputs = ["movies/*.mp4"]\nsize = "160x120"\nfps = 10\n')
	build.build(tmp_path / "gxbake.toml")
	assert intro.read_playlist(tmp_path / "out") == ["a_studio", "b_engine"]
	hdr = media.read_gcvid_header((tmp_path / "out" / "media" / "a_studio.gcvid").read_bytes())
	assert (hdr["width"], hdr["height"]) == (160, 120)
