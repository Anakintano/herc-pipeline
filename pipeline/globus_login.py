import argparse
import logging
import sys
from pathlib import Path, PurePath

import globus_sdk
from globus_sdk.experimental.globus_app import UserApp, GlobusAppConfig
from globus_sdk.experimental.tokenstorage import JSONTokenStorage
from prompt_toolkit import print_formatted_text as print_fmt, HTML

_APP_NAME = 'educelab-globuscp'
_APP_NAMESPACE = 'edu.uky.educelab.globuscp'
_CLIENT_ID = '061f00f1-2726-41dc-a097-3cff9d4f03d4'
_TOKEN_STORE_PATH = Path().home() / '.globuscp.json'
_TOKEN_STORE = JSONTokenStorage(_TOKEN_STORE_PATH, namespace=_APP_NAMESPACE)
_APP = UserApp(app_name=_APP_NAME, client_id=_CLIENT_ID,
               config=GlobusAppConfig(token_storage=_TOKEN_STORE,
                                      request_refresh_tokens=True))

ENDPOINTS = {
    'seagate03': {
        'uuid': '219646dd-ea5d-472a-9a98-f054656f3775',
        'root': PurePath('/mnt/volume4/herculaneum')
    },
    'lcc': {
        'uuid': '0297de3c-363c-467a-9e34-a511daeec6f1',
        'root': PurePath('/pscratch/seales_uksr/herculaneum')
    }
}


def test_endpoints(tc, endpoint_uuids):
    """Test that the provided endpoints are accessible for transfers"""
    logger = logging.getLogger('educelab-globuscp')
    success = True
    for uuid in endpoint_uuids:
        logger.debug(f'testing endpoint: {uuid}')
        try:
            tc.operation_ls(uuid, path="/")
        except globus_sdk.TransferAPIError as err:
            if err.info.consent_required:
                tc.add_app_scope(err.info.consent_required.required_scopes)
            else:
                raise
            success = False
    return success


def login(endpoint_uuids, force=False):
    """Login to the Globus service"""
    logger = logging.getLogger('educelab-globuscp')
    logger.debug('Logging ')
    _APP.login(force=force)
    # set up client
    tc = globus_sdk.TransferClient(app=_APP, app_name=_APP_NAME)

    # try five times to get all scopes
    success = True
    for tries in range(5):
        success = test_endpoints(tc, endpoint_uuids)
        if success:
            break

        print_fmt(HTML('<ansiyellow>Endpoints require additional scopes. '
                       'Please login again.</ansiyellow>'))
        _APP.login()
        print()
    if not success:
        raise RuntimeError('Failed to login to Globus')
    return tc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--force', '-f', action='store_true',
                        help='force new login')
    args = parser.parse_args()

    try:
        login([v['uuid'] for v in ENDPOINTS.values()], force=args.force)
    except RuntimeError as err:
        print(err)
        sys.exit(1)
    print('Login successful')


if __name__ == '__main__':
    main()
