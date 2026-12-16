"""Tests for reading a pgs-recon run's manifest out of a directory.

pgs-recon 2.0 renamed its manifest `metadata.json` -> `pgs-recon.json`, which is
also the name our own dataset record has always used. Three files can now sit
under two names in the same tree, and picking the wrong one is silent: a
registration job would calibrate against nothing, or record a mesh path that
does not exist, hours after the reconstruction it belongs to finished.

`metadata.py` is pure stdlib, so unlike the planner tests these need none of the
pipeline extras.
"""
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.pipeline

import metadata as pipeline_meta


def write_json(path: Path, data) -> Path:
    path.write_text(json.dumps(data))
    return path


def recon_manifest(sfm='mvg/recon_dir/autoscale_sfm.bin',
                   mesh='mvs/run.obj') -> dict:
    """A 2.0-shaped manifest: stage records, and a `paths` naming no artifacts."""
    return {
        'stages': {
            'convert': {'status': 'complete', 'inputs': {'sfm': sfm}},
            'texture': {'status': 'complete', 'outputs': {'mesh': mesh},
                        'elapsed_s': 1740, 'max_rss': 64_000_000,
                        'max_rss_units': 'kb', 'max_rss_exact': True},
        },
        'paths': {'output': '/somewhere/else', 'mvg': 'mvg', 'mvs': 'mvs'},
    }


def dataset_record() -> dict:
    """The shape `is_pipeline_metadata()` recognizes as one of ours."""
    return {'schema_version': '2.0', 'dataset_type': 'pgs_processed',
            'complete': False, 'environment': {'stages': []}}


# --------------------------------------------------------------------------
# which file is the manifest
# --------------------------------------------------------------------------

def test_prefers_the_2_0_name(tmp_path):
    write_json(tmp_path / 'pgs-recon.json', recon_manifest())
    write_json(tmp_path / 'metadata.json', dataset_record())
    found = pipeline_meta.find_recon_manifest(tmp_path)
    assert found == tmp_path / 'pgs-recon.json'


def test_falls_back_to_the_pre_2_0_name(tmp_path):
    # An intermediate.tar.gz built before the rename carries this one.
    write_json(tmp_path / 'metadata.json', recon_manifest())
    found = pipeline_meta.find_recon_manifest(tmp_path)
    assert found == tmp_path / 'metadata.json'


def test_our_own_record_is_never_mistaken_for_a_manifest(tmp_path):
    # The recon working directory during a staged run: our record is written
    # under the manifest's old name from the first job on.
    write_json(tmp_path / 'metadata.json', dataset_record())
    assert pipeline_meta.find_recon_manifest(tmp_path) is None


def test_no_manifest_at_all(tmp_path):
    assert pipeline_meta.find_recon_manifest(tmp_path) is None


# --------------------------------------------------------------------------
# what gets read out of it
# --------------------------------------------------------------------------

@pytest.mark.parametrize('name', pipeline_meta.RECON_MANIFEST_NAMES)
def test_sfm_scene_resolves_under_either_name(tmp_path, name):
    rel = 'mvg/recon_dir/autoscale_sfm.bin'
    write_json(tmp_path / name, recon_manifest(sfm=rel))
    scene = tmp_path / rel
    scene.parent.mkdir(parents=True)
    scene.touch()
    assert pipeline_meta.recon_sfm_scene(tmp_path) == scene


def test_sfm_scene_is_none_when_the_recorded_file_is_absent(tmp_path):
    # Recorded but not extracted: the caller must not hand a path that isn't
    # there to pgs-calibrate.
    write_json(tmp_path / 'pgs-recon.json', recon_manifest())
    assert pipeline_meta.recon_sfm_scene(tmp_path) is None


@pytest.mark.parametrize('name', pipeline_meta.RECON_MANIFEST_NAMES)
def test_textured_mesh_resolves_under_either_name(tmp_path, name):
    write_json(tmp_path / name, recon_manifest(mesh='mvs/run.obj'))
    # Recorded, not resolved: the caller names this to tar to extract it.
    assert pipeline_meta.recon_textured_mesh_rel(tmp_path) == 'mvs/run.obj'


def test_textured_mesh_is_none_when_texture_never_ran(tmp_path):
    manifest = recon_manifest()
    del manifest['stages']['texture']
    write_json(tmp_path / 'pgs-recon.json', manifest)
    assert pipeline_meta.recon_textured_mesh_rel(tmp_path) is None


def test_stage_stats_are_lifted_with_pgs_recon_s_own_keys(tmp_path):
    write_json(tmp_path / 'pgs-recon.json', recon_manifest())
    stats = {e['stage']: e for e in pipeline_meta.recon_stage_stats(tmp_path)}
    assert set(stats) == {'convert', 'texture'}
    assert stats['texture']['max_rss'] == 64_000_000
    assert stats['texture']['max_rss_units'] == 'kb'
    # Keys pgs-recon didn't record are absent rather than null.
    assert 'elapsed_s' not in stats['convert']


def test_coarsen_s_face_counts_survive_the_intermediate_archive(tmp_path):
    # `coarsen` records its face counts as stage *facts* rather than outputs
    # (pgs-recon ADR 0009), and they are its drift canary: the achieved ratio
    # was only ever visible in RefineMesh's log, which the stage exists to
    # switch off. The allowlist would drop them, and the manifest holding them
    # goes into intermediate.tar.gz -- so a rig or --densify-resolution-level
    # change would move the ratio off 0.375 with nothing in the dataset to say
    # so.
    manifest = recon_manifest()
    manifest['stages']['coarsen'] = {
        'status': 'complete', 'elapsed_s': 328.6,
        'input_faces': 26_030_684, 'target_faces': 9_761_506,
        'achieved_faces': 9_761_506, 'achieved_ratio': 0.375,
    }
    write_json(tmp_path / 'pgs-recon.json', manifest)
    stats = {e['stage']: e for e in pipeline_meta.recon_stage_stats(tmp_path)}
    assert stats['coarsen']['input_faces'] == 26_030_684
    assert stats['coarsen']['achieved_ratio'] == 0.375
    # And only there: no other stage records them, and the allowlist must not
    # invent a null for a stage that never had one.
    assert 'achieved_ratio' not in stats['texture']


def test_stage_stats_ignore_our_own_record(tmp_path):
    # After packaging, the only metadata.json left is ours; its `environment.
    # stages` must never be read back as if it were pgs-recon's.
    write_json(tmp_path / 'metadata.json', dataset_record())
    assert pipeline_meta.recon_stage_stats(tmp_path) == []


# --------------------------------------------------------------------------
# our own record
# --------------------------------------------------------------------------

def test_dataset_record_round_trips_through_the_working_dir(tmp_path):
    record = dataset_record()
    path = pipeline_meta.write_metadata(tmp_path, record)
    assert path == tmp_path / 'metadata.json'
    assert pipeline_meta.read_metadata(tmp_path) == record


def test_reading_a_recon_manifest_as_our_record_is_a_missing_file(tmp_path):
    # A pre-2.0 pgs-recon writing into the working dir must read as "no dataset
    # record here", not as a record with every field missing.
    write_json(tmp_path / 'metadata.json', recon_manifest())
    with pytest.raises(FileNotFoundError):
        pipeline_meta.read_metadata(tmp_path)


def test_closing_a_stage_entry_records_what_it_cost():
    record = dataset_record()
    pipeline_meta.append_stage_entry(record, 'refine', slurm_job_id='1',
                                     slurm_node='n1', argv=['x'])
    closed = pipeline_meta.close_stage_entry(record, peak_rss_kb=160 * 1024 ** 2)
    assert closed['peak_rss_kb'] == 160 * 1024 ** 2
    assert closed['finished'] is not None


def test_an_unmeasured_stage_entry_keeps_a_null_peak():
    # Nothing measured (no container, or no wait4) must read as "unknown", not
    # as a peak of zero that a sizing pass would believe.
    record = dataset_record()
    pipeline_meta.append_stage_entry(record, 'calibrate', slurm_job_id='1',
                                     slurm_node='n1', argv=['x'])
    assert pipeline_meta.close_stage_entry(record)['peak_rss_kb'] is None


def test_finalize_records_the_final_stage_s_peak(tmp_path):
    record = dataset_record()
    pipeline_meta.append_stage_entry(record, 'finish', slurm_job_id='1',
                                     slurm_node='n1', argv=['x'])
    pipeline_meta.finalize(tmp_path, record, {}, peak_rss_kb=64_000_000)
    entry = record['environment']['stages'][-1]
    assert entry['peak_rss_kb'] == 64_000_000


def test_finalize_marks_the_same_file_complete(tmp_path):
    record = dataset_record()
    pipeline_meta.write_metadata(tmp_path, record)
    final = pipeline_meta.finalize(tmp_path, record, {'mesh': {'path': 'a.obj'}})
    assert final == tmp_path / 'metadata.json'
    written = json.loads(final.read_text())
    assert written['complete'] is True
    assert written['outputs'] == {'mesh': {'path': 'a.obj'}}
    assert not list(tmp_path.glob('*.tmp'))


# --------------------------------------------------------------------------
# mesh sidecars
# --------------------------------------------------------------------------

def write_mesh(dir_path: Path, stem: str, pages: int) -> Path:
    """A minimal OBJ + MTL naming `pages` texture images, as OpenMVS splits one."""
    obj = dir_path / f'{stem}.obj'
    obj.write_text(f'mtllib {stem}.mtl\nv 0 0 0\n')
    names = [f'{stem}.jpg'] + [f'{stem}{i}.jpg' for i in range(1, pages)]
    (dir_path / f'{stem}.mtl').write_text(
        ''.join(f'newmtl m{i}\nmap_Kd {n}\n' for i, n in enumerate(names)))
    for name in names:
        (dir_path / name).write_bytes(b'x')
    return obj


def test_sidecars_follow_every_page_of_a_split_atlas(tmp_path):
    # The cap (pipeline_recon.TEXTURE_MAX_SIZE) is what makes this a list: a mesh
    # over it ships as several pages, so nothing may assume `<stem>.jpg` alone.
    mesh = write_mesh(tmp_path, 'scan_IR940', pages=3)
    assert [p.name for p in pipeline_meta.mesh_sidecars(mesh)] == [
        'scan_IR940.mtl', 'scan_IR940.jpg', 'scan_IR9401.jpg',
        'scan_IR9402.jpg']


def test_sidecars_skip_references_that_do_not_resolve(tmp_path):
    # A record of what shipped, not a validator: a missing page is left out
    # rather than raising in the middle of finalizing a finished dataset.
    mesh = write_mesh(tmp_path, 'scan', pages=2)
    (tmp_path / 'scan1.jpg').unlink()
    assert [p.name for p in pipeline_meta.mesh_sidecars(mesh)] == [
        'scan.mtl', 'scan.jpg']


def test_sidecars_are_empty_when_the_mesh_names_no_material(tmp_path):
    mesh = tmp_path / 'bare.obj'
    mesh.write_text('v 0 0 0\n')
    assert pipeline_meta.mesh_sidecars(mesh) == []
