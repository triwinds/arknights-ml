import hashlib
import json
import os
from collections import Counter
from functools import lru_cache

import cv2
import numpy as np
from github import Github

from event_util import handle_special_item
from net_util import request_get

collect_path = 'images/collect/'
INVALID_FILENAME_CHARS = {'%', '/', '\\', ':', '*', '?', '"', '<', '>', '|'}
WINDOWS_RESERVED_FILENAMES = {
    'CON', 'PRN', 'AUX', 'NUL',
    'COM1', 'COM2', 'COM3', 'COM4', 'COM5', 'COM6', 'COM7', 'COM8', 'COM9',
    'LPT1', 'LPT2', 'LPT3', 'LPT4', 'LPT5', 'LPT6', 'LPT7', 'LPT8', 'LPT9',
}


def update_items():
    global items
    print('update_items')
    resp = request_get(
        'https://raw.githubusercontent.com/Kengxxiao/ArknightsGameData/master/zh_CN/gamedata/excel/item_table.json')
    md5 = hashlib.md5()
    md5.update(resp.content)
    items_map = resp.json()['items']
    items = [item for item in items_map.values()]
    data = {
        'hash': md5.hexdigest(),
        'data': items
    }
    remove_flag = False
    if os.path.exists('items.json'):
        with open('items.json', 'r', encoding='utf-8') as f:
            old_data = json.load(f)
            if old_data.get('hash') != data['hash']:
                remove_flag = True
    else:
        remove_flag = True

    if remove_flag:
        print('remove old collect')
        import clear_collect
        clear_collect.clear_collect_folder(collect_path)

    with open('items.json', 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False)
    items = data['data']
    return data['data']


def get_items():
    if not os.path.exists('items.json'):
        return update_items()
    else:
        with open('items.json', 'r', encoding='utf-8') as f:
            return json.load(f)['data']


items = get_items()


def get_items_id_map():
    res = {}
    for item in items:
        res[item['itemId']] = item
    return res


@lru_cache(1)
def get_items_name_map():
    res = {}
    for item in items:
        res[item['name']] = item
    return res


def get_icon_id_map():
    res = {}
    for item in items:
        tmp_list = res.get(item['iconId'], [])
        tmp_list.append(item)
        res[item['iconId']] = tmp_list
    return res


def download_icons():
    update_items()
    update_flag = False
    gh_item_files = list_item_dir()
    icon_id_map = get_icon_id_map()
    supply_names = Counter(item['name'] for item in items if item['itemType'] == 'AP_SUPPLY')
    for content_file in gh_item_files:
        icon_id = content_file.name[:-4]
        tmp_list = icon_id_map.get(icon_id, [])
        for item_info in tmp_list:
            name = item_info['name']
            if item_info['itemType'] == 'AP_SUPPLY':
                # Annual supplies can share a name but have distinct icons.
                # Recheck files previously cached via the name-based lookup.
                saved = save_img(item_info['itemId'], name, content_file.download_url,
                                 refresh=supply_names[name] > 1)
            else:
                saved = save_item(name, content_file.download_url)
            if saved:
                update_flag = True
    return update_flag


def list_item_dir():
    g = Github()
    repo = g.get_repo('yuanyan3060/Arknights-Bot-Resource')
    return repo.get_contents('item')


def sanitize_item_filename(item_name):
    safe_name = []
    for ch in item_name:
        if ch in INVALID_FILENAME_CHARS or ord(ch) < 32:
            safe_name.append(f'%{ord(ch):02X}')
            continue
        safe_name.append(ch)
    safe_name = ''.join(safe_name)
    if safe_name.split('.')[0].upper() in WINDOWS_RESERVED_FILENAMES:
        safe_name = '_' + safe_name
    return safe_name or '_'


def save_item(item_name, img_url):
    if img_url.startswith('//'):
        img_url = 'https:' + img_url
    info = handle_special_item(item_name, img_url)
    if info:
        item_id, item_name, img_url = info[0], info[1], info[2]
        return save_img(item_id, item_name, img_url)

    items_name_map = get_items_name_map()
    item = items_name_map.get(item_name)
    item_id = 'other'
    if item:
        if item['itemType'] in {'MATERIAL', 'ARKPLANNER', 'ACTIVITY_ITEM', 'VOUCHER_MGACHA', 'AP_SUPPLY'} or item['itemId'].isdigit():
            item_id = item['itemId']
        if item['itemType'] not in {'ACTIVITY_ITEM', 'VOUCHER_MGACHA', 'AP_SUPPLY'} \
                and not item_id.isdigit() and item_name not in {'模组数据块', '数据增补仪', '数据增补条'}:
            item_id = 'other'
    return save_img(item_id, item_name, img_url)


def save_img(item_id, item_name, img_url, refresh=False):
    if img_url == '':
        print(f'skip {item_name}, img_url: {img_url}')
        return False
    if '家具收藏包' in item_name:
        print(f'skip 家具收藏包 [{item_name}], img_url: {img_url}')
        return False
    dirpath = os.path.join(collect_path, item_id)
    os.makedirs(dirpath, exist_ok=True)
    safe_item_name = sanitize_item_filename(item_name)
    filepath = os.path.join(dirpath, f'{safe_item_name}.png')
    if not refresh and os.path.exists(filepath):
        return False
    print(f'downloading {item_id}/{item_name} ...')
    if safe_item_name != item_name:
        print(f'safe filename: {safe_item_name}.png')
    print(f'img_url: {img_url}')
    rc = 0
    while rc <= 3:
        try:
            resp = request_get(img_url)
            resp.raise_for_status()
            data = resp.content
            if not data or cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) is None:
                raise ValueError(f'Invalid image from {img_url}')
            if os.path.exists(filepath):
                with open(filepath, 'rb') as f:
                    if f.read() == data:
                        return False
            with open(filepath, 'wb') as f:
                f.write(data)
            return True
        except Exception as e:
            print(e)
            rc += 1
    raise RuntimeError(f'save_img reach max retry count, {item_id, item_name, img_url}')


if __name__ == '__main__':
    download_icons()
