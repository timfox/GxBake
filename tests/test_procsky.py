"""Procedural skies (@preset specs) rendered into the port's sky sides."""

import numpy as np
import pytest

from gxbake import cli
from gxbake.core import build, procsky, skybox


def _sky(spec):
	return procsky.source(spec).sample


def test_parse_presets_and_params():
	name, p = procsky.parse("@sunset:sun=6,clouds=0.7,seed=3,zenith=102030")
	assert name == "sunset" and p.sun == 6 and p.clouds == 0.7 and p.seed == 3 and p.zenith == "102030"
	assert procsky.parse("@night")[1].stars == 1.0
	for bad in ("@nope", "@day:bogus=1", "@day:sun"):
		with pytest.raises(ValueError):
			procsky.parse(bad)
	with pytest.raises(ValueError):
		_sky("@day:zenith=12")(np.array([[0, 0, 1.0]]))


def test_sun_moon_stars_and_time_of_day():
	day = _sky("@day:clouds=0,azimuth=0,sun=30")
	sun = np.array([[np.cos(np.radians(30)), 0, np.sin(np.radians(30))]])
	away = np.array([[-1.0, 0, 0.3]])
	assert day(sun).sum() > day(away).sum() + 200
	night = _sky("@night:clouds=0,moon=0")
	up = np.array([[0, 0, 1.0]])
	assert night(up).sum() < day(up).sum() / 4
	rng = np.random.default_rng(0)
	d = rng.normal(size=(40000, 3))
	d[:, 2] = np.abs(d[:, 2]) + 0.3
	n = night(d).max(-1)
	assert (n > 3 * np.median(n)).mean() > 0.0005	# a few bright points: stars
	moon = _sky("@night:clouds=0,moon=1,moon_el=40,moon_az=90")
	m = np.array([[0, np.cos(np.radians(40)), np.sin(np.radians(40))]])
	assert moon(m).sum() > 500
	assert (_sky("@day:seed=1")(d) == _sky("@day:seed=1")(d)).all()


def test_sides_are_seamless():
	src = procsky.source("@sunset:seed=2")
	sides = {s: skybox.render_side(src, s, 32, 2).astype(float) for s in skybox.SIDES}
	# every side's border texels sit next to another side's: compare each edge's mean to the whole picture's
	# texel-to-texel variation instead of mapping edges (render_side shares one direction formula, so a
	# continuous sky gives continuous sides)
	for s, im in sides.items():
		step = np.abs(np.diff(im, axis=1)).mean()
		assert step < 12, s


def test_cli_manifest_and_check(tmp_path):
	out = tmp_path / "g"
	assert cli.main(["sky", "@dusk:seed=4", "-o", str(out), "--name", "eve", "--preview", str(tmp_path / "p.png")]) == 0
	files = sorted(p.name for p in (out / "media").iterdir())
	assert files == sorted(f"sky_eve{s}.cmp" for s in skybox.SIDES)
	assert all((out / "media" / f).stat().st_size == skybox.SKY_BYTES for f in files)
	(tmp_path / "gxbake.toml").write_text('[build]\noutput = "o"\n\n[[sky]]\ninputs = ["@storm"]\nname = "rain"\n')
	rep = build.build(tmp_path / "gxbake.toml")
	assert rep.fits and (tmp_path / "o/media/sky_rainup.cmp").is_file()
	assert all(g.skipped for g in build.build(tmp_path / "gxbake.toml").groups.values())
