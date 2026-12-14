"""Reuse existing results; warn only about relevant, recorded configuration changes."""

import json
import warnings
import os
import posixpath


def _comparison_configuration(value, key=None):
    if isinstance(value, dict):
        if 'path' in value and 'size' in value:
            path = posixpath.normpath(value['path'].replace('\\', '/'))
            if posixpath.splitext(path)[1] in {'.py', '.ipynb'}:
                return None
            # Legacy fingerprints have no content hash. Timestamps alone do not prove a data change.
            return {'path': path, 'size': value['size']}
        return {name: _comparison_configuration(item, name) for name, item in value.items() if name not in {'mtime_ns', 'chunk_size'}}
    if isinstance(value, (list, tuple)):
        items = [_comparison_configuration(item) for item in value]
        items = [item for item in items if item is not None]
        if key == 'inputs' and all(isinstance(item, dict) and 'path' in item for item in items):
            return {item['path']: item for item in items}
        if key in {'celltype_pairs', 'correlation_methods', 'gene_sets', 'excluded_celltypes'}:
            return sorted(items, key=lambda item: json.dumps(item, sort_keys=True))
        return items
    return value


def configuration_changes(cached, current):
    """Compare analysis settings and data identities/sizes, ignoring incidental file metadata."""
    if not isinstance(cached, dict) or not cached:
        return []
    # Callers select the settings relevant to this calculation; backend provenance can remain extra.
    cached = _comparison_configuration({key: value for key, value in cached.items() if key in current})
    current = _comparison_configuration(current)

    def changed_keys(old, new, prefix=''):
        if isinstance(old, dict) and isinstance(new, dict):
            changes = []
            for key in sorted(old.keys() | new.keys()):
                name = f'{prefix}.{key}' if prefix else key
                if key not in old or key not in new:
                    changes.append(name)
                else:
                    changes.extend(changed_keys(old[key], new[key], name))
            return changes
        return [prefix] if old != new else []

    return changed_keys(cached, current)


def warn_cache_changes(path, current, cached=None, configuration_path=None):
    """Warn without invalidating a cache; absent or unreadable provenance is not evidence of change."""
    try:
        if configuration_path is not None:
            with open(configuration_path, encoding='utf-8') as handle:
                cached = json.load(handle)
        elif isinstance(cached, (str, bytes)):
            cached = json.loads(cached)
    except (OSError, TypeError, ValueError):
        return []
    changes = configuration_changes(cached, current)
    if changes:
        details = ', '.join(changes[:3])
        if len(changes) > 3:
            details += f' and {len(changes) - 3} more'
        warnings.warn(f'{os.path.basename(path)}: changed {details}; reusing existing output because overwrite=False. Set overwrite=True to rebuild.', stacklevel=2)
    return changes
