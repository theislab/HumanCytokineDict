"""Build the mouse AnnData input from the Single Cell Portal count export."""

import gzip
import json
import tempfile
import warnings
import os

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from .comparison_utils import fingerprint
from .greek_letters import spell_greek
from .cache_policy import warn_cache_changes



def open_export(path, mode='rt'):
    """Detect gzip content, including downloads whose filenames end in .tsv."""
    with open(path, 'rb') as handle:
        compressed = handle.read(2) == b'\x1f\x8b'
    return gzip.open(path, mode) if compressed else open(path, mode)


def read_names(path):
    with open_export(path) as handle:
        frame = pd.read_csv(handle, sep='\t', header=None, dtype=str)
    if frame.shape[1] != 1 or frame[0].isna().any() or frame[0].duplicated().any():
        raise ValueError(f'Expected one unique, nonmissing identifier per line in {path}.')
    return pd.Index(frame[0].to_numpy())


def read_metadata(path, barcodes, normalize_cytokine):
    with open_export(path) as handle:
        header = handle.readline().rstrip('\r\n').split('\t')
        types = handle.readline().rstrip('\r\n').split('\t')
    if header[0] != 'NAME' or types[0] != 'TYPE' or len(header) != len(types):
        raise ValueError('Expected the Single Cell Portal NAME header and TYPE annotation row.')
    with open_export(path) as handle:
        obs = pd.read_csv(handle, sep='\t', skiprows=[1], dtype=str).set_index('NAME')
    required = {'celltype', 'cyt', 'rep', 'biosample_id', 'nCount_RNA', 'nFeature_RNA'}
    if not required.issubset(obs.columns) or obs[list(required)].isna().any().any():
        raise ValueError('Mouse metadata must contain cell type, cytokine, mouse identity, replicate, and count QC annotations.')
    if not obs.index.is_unique or len(obs) != len(barcodes) or len(barcodes.difference(obs.index)):
        raise ValueError('Metadata must identify every matrix barcode exactly once.')
    obs = obs.loc[barcodes].copy()
    for column, kind in zip(header[1:], types[1:]):
        if kind == 'numeric':
            obs[column] = pd.to_numeric(obs[column], errors='raise')
        else:
            conversion = {value: spell_greek(value) for value in obs[column].dropna().unique()}
            obs[column] = obs[column].map(conversion)
    obs['celltype_source'] = obs['celltype']
    obs['cytokine'] = obs['cyt'].map(normalize_cytokine)
    obs['rep_source'] = obs['rep']
    obs['rep'] = obs['rep'].map(lambda value: f'rep{int(value.removeprefix("rep"))}')
    if obs.groupby('biosample_id')[['cytokine', 'rep']].nunique().gt(1).any().any():
        raise ValueError('A mouse identity maps to multiple cytokine/replicate combinations.')
    if obs.groupby(['cytokine', 'rep'])['biosample_id'].nunique().gt(1).any():
        raise ValueError('A cytokine/replicate combination maps to multiple mice.')
    for column in ['nCount_RNA', 'nFeature_RNA']:
        values = obs[column].to_numpy()
        if not np.isfinite(values).all() or (values < 0).any() or not np.equal(values, np.floor(values)).all():
            raise ValueError(f'{column} must contain nonnegative integer QC totals.')
    obs.index.name = 'cell'
    return obs


def count_blocks(handle, block_bytes):
    remainder = b''
    while chunk := handle.read(block_bytes):
        payload = remainder + chunk
        boundary = payload.rfind(b'\n')
        if boundary < 0:
            remainder = payload
            continue
        yield payload[:boundary + 1]
        remainder = payload[boundary + 1:]
    if remainder.strip():
        yield remainder


def stream_counts(matrix_path, destination, obs, keep, block_bytes):
    """Write sorted gene-by-cell Matrix Market entries directly as cell-by-gene CSR."""
    expected_features = obs['nFeature_RNA'].to_numpy(dtype=np.int64)
    expected_counts = obs['nCount_RNA'].to_numpy(dtype=np.int64)
    observed_features = np.zeros(len(obs), dtype=np.int64)
    observed_counts = np.zeros(len(obs), dtype=np.float64)
    with open_export(matrix_path, 'rb') as handle, h5py.File(destination, 'a') as output:
        if handle.readline().strip().lower() != b'%%matrixmarket matrix coordinate integer general':
            raise ValueError('Expected a Matrix Market coordinate matrix of raw integer counts.')
        line = handle.readline()
        while line.startswith(b'%'):
            line = handle.readline()
        n_genes, n_cells, n_entries = map(int, line.split())
        if n_cells != len(obs) or n_genes != int(output['X'].attrs['shape'][1]):
            raise ValueError('Matrix dimensions do not match barcodes and features.')
        if n_entries != expected_features.sum():
            raise ValueError('Matrix entry count does not match metadata nFeature_RNA totals.')
        retained_entries = int(expected_features[keep].sum())
        group = output['X']
        for name in ['data', 'indices']:
            attributes = dict(group[name].attrs)
            del group[name]
            dataset = group.create_dataset(name, shape=(retained_entries,), maxshape=(None,), chunks=(262144,), dtype='int32', compression='gzip', compression_opts=1)
            dataset.attrs.update(attributes)
        indptr = np.r_[0, expected_features[keep].cumsum()]
        del group['indptr']
        group.create_dataset('indptr', data=indptr.astype('int64' if retained_entries > np.iinfo(np.int32).max else 'int32'))
        read_entries, written_entries, previous_position, progress = 0, 0, -1, 0
        for payload in count_blocks(handle, block_bytes):
            with warnings.catch_warnings():
                warnings.simplefilter('error', DeprecationWarning)
                entries = np.fromstring(payload, sep=' ', dtype=np.int64)
            if not entries.size or entries.size % 3:
                raise ValueError('Malformed Matrix Market count entries.')
            entries = entries.reshape(-1, 3)
            genes, cells, counts = entries[:, 0] - 1, entries[:, 1] - 1, entries[:, 2]
            if (genes < 0).any() or (genes >= n_genes).any() or (cells < 0).any() or (cells >= n_cells).any():
                raise ValueError('Matrix Market gene or cell index is out of bounds.')
            if (counts <= 0).any() or (counts > np.iinfo(np.int32).max).any():
                raise ValueError('Sparse entries must be positive raw counts representable as int32.')
            positions = cells * n_genes + genes
            if positions[0] <= previous_position or (np.diff(positions) <= 0).any():
                raise ValueError('Count entries must be unique and sorted by cell column, then gene row.')
            previous_position = int(positions[-1])
            observed_features += np.bincount(cells, minlength=n_cells)
            observed_counts += np.bincount(cells, weights=counts, minlength=n_cells)
            retained = keep[cells]
            stop = written_entries + int(retained.sum())
            if stop > retained_entries:
                raise ValueError('Retained matrix entries exceed metadata totals.')
            group['data'][written_entries:stop] = counts[retained].astype(np.int32)
            group['indices'][written_entries:stop] = genes[retained].astype(np.int32)
            written_entries = stop
            read_entries += len(entries)
            if read_entries * 10 // n_entries > progress:
                progress = read_entries * 10 // n_entries
                print(f'Read {read_entries:,}/{n_entries:,} count entries ({100 * read_entries / n_entries:.0f}%)', flush=True)
        if read_entries != n_entries or written_entries != retained_entries:
            raise ValueError('Matrix entry count does not match the declared dimensions.')
        if not np.array_equal(observed_features, expected_features) or not np.array_equal(observed_counts, expected_counts):
            raise ValueError('Matrix UMI or detected-gene totals do not match the metadata for every cell.')


def build_mouse_input(raw_dir, path, root_dir, normalize_cytokine, overwrite=False, block_bytes=32 * 1024 * 1024):
    """Cache full raw counts with curated cell labels, excluding annotated doublets."""
    raw_dir, path = os.fspath(raw_dir), os.fspath(path)
    filenames = {'counts': 'counts.mtx.gz', 'barcodes': 'barcodes.tsv', 'features': 'features.tsv', 'metadata': 'metadata.txt.gz'}
    sources = {name: os.path.join(raw_dir, filename) for name, filename in filenames.items()}
    reusable = os.path.exists(path) and not overwrite
    try:
        configuration = {'sources': {name: fingerprint(source, root_dir) for name, source in sources.items()}, 'excluded_celltypes': ['doublet'], 'counts': 'raw_integer_CSR', 'cell_sampling': 'all_available_cells'}
    except OSError as exc:
        if not reusable:
            raise
        warnings.warn(f'Cannot validate mouse input sources ({exc}); reusing {os.path.basename(path)} because overwrite=False. Set overwrite=True to rebuild.', stacklevel=2)
        return path
    if reusable:
        cached = ad.read_h5ad(path, backed='r')
        try:
            warn_cache_changes(path, configuration, cached=cached.uns.get('configuration_json'))
        finally:
            cached.file.close()
        print(f'Using cached mouse input: {os.path.basename(path)}', flush=True)
        return path
    barcodes, genes = read_names(sources['barcodes']), read_names(sources['features'])
    obs = read_metadata(sources['metadata'], barcodes, normalize_cytokine)
    keep = ~obs['celltype'].eq('doublet').to_numpy()
    if not keep.any():
        raise ValueError('No cells remain after excluding annotated doublets.')
    var = pd.DataFrame(index=pd.Index(genes, name='gene'))
    uns = {'configuration_json': json.dumps(configuration, sort_keys=True), 'n_input_cells': len(obs), 'n_excluded_doublets': int((~keep).sum()), 'counts_validated_against_metadata': True}
    print(f'Rebuilding {int(keep.sum()):,} cells x {len(genes):,} genes; excluding {int((~keep).sum()):,} doublets', flush=True)
    with tempfile.TemporaryDirectory(prefix='.mouse_counts_', dir=os.path.dirname(path) or '.') as directory:
        temporary = os.path.join(directory, os.path.basename(path))
        ad.AnnData(X=sparse.csr_matrix((int(keep.sum()), len(genes)), dtype=np.int32), obs=obs.loc[keep].copy(), var=var, uns=uns).write_h5ad(temporary, compression='gzip', compression_opts=1)
        stream_counts(sources['counts'], temporary, obs, keep, block_bytes)
        os.replace(temporary, path)
    print(f'Saved rebuilt mouse input: {path}', flush=True)
    return path
