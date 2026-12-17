"""Upload selected transfer artifacts to an existing private AOSS/S3 bucket.

Credentials are loaded by boto3 from the caller's protected configuration or
environment. They are never printed, copied into the package, or stored here.
An explicit --upload is required. No object deletion or public ACL is used.
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit


def hashes(path):
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(chunk)
            md5.update(chunk)
    return sha.hexdigest(), base64.b64encode(md5.digest()).decode('ascii')


def remote_sha(client, bucket, key):
    body = client.get_object(Bucket=bucket, Key=key)['Body']
    h = hashlib.sha256()
    try:
        for chunk in iter(lambda: body.read(1024 * 1024), b''):
            h.update(chunk)
    finally:
        body.close()
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--endpoint', required=True)
    parser.add_argument('--bucket', required=True)
    parser.add_argument('--prefix', required=True)
    parser.add_argument('--region', default='cn-sh-01')
    parser.add_argument('--profile')
    parser.add_argument('--credentials-file', type=Path)
    parser.add_argument('--config-file', type=Path)
    parser.add_argument('--upload', action='store_true')
    parser.add_argument('--receipt', type=Path, default=Path(__file__).with_name('UPLOAD_RECEIPT.json'))
    parser.add_argument('files', nargs='+', type=Path)
    options = parser.parse_args()
    url = urlsplit(options.endpoint)
    assert url.scheme == 'https' and url.hostname and not url.username and not url.password
    assert not url.query and not url.fragment and url.path in ('', '/')
    assert re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9.-]*', options.bucket)
    prefix = options.prefix.strip('/')
    assert prefix and '..' not in prefix.split('/') and '\\' not in prefix
    assert len({f.name for f in options.files}) == len(options.files)
    artifacts = []
    for path in options.files:
        path = path.resolve(strict=True)
        assert path.is_file() and not path.is_symlink()
        assert 0 < path.stat().st_size < 5 * 1024 ** 3, 'Only finite single-put artifacts below 5 GiB'
        assert path.suffix in ('.gz', '.json', '.md', '.txt', '.sha256', '.py', '.sh')
        assert not any(word in path.name.lower() for word in ('credential', 'secret', 'private_key'))
        digest, md5 = hashes(path)
        artifacts.append(dict(path=path, key=prefix + '/' + path.name,
                              bytes=path.stat().st_size, sha256=digest, md5=md5))
    public_plan = dict(endpoint=options.endpoint, bucket=options.bucket, prefix=prefix,
        upload_requested=options.upload, objects=[{k: v for k, v in a.items() if k not in ('path', 'md5')}
                                                 for a in artifacts])
    print(json.dumps(public_plan, ensure_ascii=False), flush=True)
    if not options.upload:
        return
    if options.credentials_file:
        os.environ['AWS_SHARED_CREDENTIALS_FILE'] = str(options.credentials_file.resolve(strict=True))
    if options.config_file:
        os.environ['AWS_CONFIG_FILE'] = str(options.config_file.resolve(strict=True))
    os.environ.setdefault('AWS_EC2_METADATA_DISABLED', 'true')
    import boto3
    from botocore.config import Config
    from botocore.exceptions import ClientError, NoCredentialsError, ProfileNotFound
    try:
        session = boto3.Session(profile_name=options.profile, region_name=options.region)
        if session.get_credentials() is None:
            raise NoCredentialsError()
        client = session.client('s3', endpoint_url=options.endpoint,
            config=Config(signature_version='s3v4', s3={'addressing_style': 'path'},
                          connect_timeout=15, read_timeout=120,
                          retries={'max_attempts': 3, 'mode': 'standard'}))
        client.head_bucket(Bucket=options.bucket)
        receipt = dict(endpoint=options.endpoint, bucket=options.bucket, prefix=prefix,
                       status='in_progress', objects=[])
        for item in artifacts:
            exists = False
            try:
                head = client.head_object(Bucket=options.bucket, Key=item['key'])
                exists = True
                assert head['ContentLength'] == item['bytes'], 'Destination exists with different size'
                assert remote_sha(client, options.bucket, item['key']) == item['sha256'], 'Destination exists with different contents'
            except ClientError as error:
                code = str(error.response.get('Error', {}).get('Code', ''))
                if code not in ('404', 'NoSuchKey', 'NotFound'):
                    raise
            if not exists:
                with item['path'].open('rb') as stream:
                    client.put_object(Bucket=options.bucket, Key=item['key'], Body=stream,
                                      ContentLength=item['bytes'], ContentMD5=item['md5'],
                                      Metadata={'sha256': item['sha256']}, ACL='private')
                head = client.head_object(Bucket=options.bucket, Key=item['key'])
                assert head['ContentLength'] == item['bytes']
                assert remote_sha(client, options.bucket, item['key']) == item['sha256'], 'Remote readback SHA256 mismatch'
            row = dict(key=item['key'], uri=f"s3://{options.bucket}/{item['key']}",
                       bytes=item['bytes'], sha256=item['sha256'],
                       full_readback_verified=True, already_present=exists)
            receipt['objects'].append(row)
            options.receipt.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
            print(json.dumps(row, ensure_ascii=False), flush=True)
        receipt['status'] = 'complete'
        options.receipt.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    except (ClientError, NoCredentialsError, ProfileNotFound) as error:
        # Never print raw SDK responses or credential configuration.
        code = error.response.get('Error', {}).get('Code', '') if isinstance(error, ClientError) else type(error).__name__
        print(json.dumps(dict(status='upload_failed', error_code=code)), file=sys.stderr)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
