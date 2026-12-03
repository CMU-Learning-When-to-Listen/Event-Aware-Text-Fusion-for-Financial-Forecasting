#!/usr/bin/env python3
"""Verify a private W&B destination and round-trip a hardware-only artifact.

Supply WANDB_API_KEY via the notebook's GSF_WANDB_API_KEY secret. Never pass it
as an argument. This command performs no training and reads no market inputs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', default='gs-fuse-research-reset')
    p.add_argument('--hardware-report', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if not os.environ.get('WANDB_API_KEY'):
        raise RuntimeError('Missing dedicated secret in process environment')
    if args.out.exists():
        raise FileExistsError('New receipt directory required')
    import wandb
    from wandb_gql import gql
    from wandb.apis._generated import CREATE_PROJECT_GQL, UpsertModelInput
    wandb.login(key=os.environ['WANDB_API_KEY'], verify=True)
    api = wandb.Api(timeout=45)
    entity = api.default_entity
    if not entity:
        raise RuntimeError('No verified W&B entity')
    variables = {'name': args.project, 'entity': entity}
    # The SDK's generic GetProject fragment omits access; request it explicitly.
    project_query = gql('query($name: String!, $entity: String!) { project(name: $name, entityName: $entity) { name access } }')
    result = api.client.execute(project_query, variables)
    project = result.get('project')
    if not project:
        value = UpsertModelInput(name=args.project, entity_name=entity, access='PRIVATE')
        api.client.execute(gql(CREATE_PROJECT_GQL), {'input': value.model_dump(by_alias=True, exclude_none=True)})
        project = api.client.execute(project_query, variables).get('project')
    if not project or str(project.get('access', '')).lower() != 'private':
        raise RuntimeError('Destination is not verified private')
    hardware = json.loads(args.hardware_report.read_text())
    if hardware.get('gpu_count') != 1 or not hardware.get('device_0_native_bf16_recipe_compatible'):
        raise RuntimeError('Hardware requirement not met')
    args.out.mkdir(parents=True, exist_ok=False)
    run_id = 'connection-' + hashlib.sha256(args.hardware_report.read_bytes()).hexdigest()[:16]
    run = wandb.init(entity=entity, project=args.project, id=run_id, resume='allow',
        job_type='connection-check', name='colab-connection-check', save_code=False,
        config={'phase': 'connection-check', 'market_training': False,
                'source_commit': hardware['source_commit']},
        settings=wandb.Settings(init_timeout=60))
    run.log({'connection_check': 1, 'market_training': 0})
    artifact = wandb.Artifact(name=run_id + '-hardware', type='preflight')
    artifact.add_file(str(args.hardware_report), name='hardware.json')
    logged = run.log_artifact(artifact)
    logged.wait(timeout=60)
    run_url = run.url
    artifact_name = logged.qualified_name
    run.finish()
    restored = api.artifact(artifact_name).download(root=str(args.out/'readback'))
    original_sha = hashlib.sha256(args.hardware_report.read_bytes()).hexdigest()
    if hashlib.sha256((Path(restored)/'hardware.json').read_bytes()).hexdigest() != original_sha:
        raise RuntimeError('Artifact readback mismatch')
    # Artifact persistence and the run-summary index can become visible at
    # different times. Re-open the API instead of reusing a cached Run object.
    for attempt in range(6):
        summary = dict(wandb.Api(timeout=15).run(f'{entity}/{args.project}/{run_id}').summary)
        if summary.get('connection_check') == 1:
            break
        time.sleep(2 * (attempt + 1))
    else:
        raise RuntimeError('Run summary readback mismatch')
    receipt = {'entity': entity, 'project': args.project, 'visibility': 'private',
        'run_id': run_id, 'run_url': run_url, 'artifact': artifact_name,
        'artifact_sha256': original_sha, 'roundtrip_verified': True,
        'wandb_version': wandb.__version__, 'market_training': False}
    (args.out/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print('GSF_WANDB_CONNECTED ' + json.dumps(receipt), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        # Authentication exceptions must never echo credential-bearing objects.
        print('GSF_WANDB_BOOTSTRAP_FAILED ' + type(exc).__name__, file=sys.stderr)
        sys.exit(1)
