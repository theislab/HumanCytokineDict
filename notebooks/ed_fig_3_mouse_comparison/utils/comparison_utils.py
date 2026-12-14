"""Data processing for the mouse comparison notebooks; plotting stays in notebooks."""

import ast
import io
import json
import warnings
from datetime import datetime, timezone
import os

import anndata as ad
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse

from .cache_policy import warn_cache_changes

def save_table(df, path, index=False):
    path = os.fspath(path)
    temporary = path + '.tmp'
    if os.path.splitext(path)[1] == '.parquet':
        df.to_parquet(temporary, index=index)
    else:
        df.to_csv(temporary, index=index)
    os.replace(temporary, path)

def save_json(obj, path):
    path = os.fspath(path)
    temporary = path + '.tmp'
    with open(temporary, 'w', encoding='utf-8') as handle:
        handle.write(json.dumps(obj, indent=2, default=str) + '\n')
    os.replace(temporary, path)

def fingerprint(path, root_dir):
    path = os.path.realpath(os.fspath(path))
    stat = os.stat(path)
    return {'path': os.path.relpath(path, root_dir).replace(os.sep, '/'), 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}

def prepare_mouse_pseudobulk(source, celltype, normalize_cytokine, chunk_size=2048):
    """Sum raw counts within each mouse, cell type, and condition."""
    rows = np.flatnonzero(source.obs['celltype'].astype(str).to_numpy() == celltype)
    obs = source.obs.iloc[rows][['cytokine', 'rep']].copy()
    if obs.isna().any().any():
        raise ValueError(f'Missing treatment or replicate in {celltype}')
    obs['cytokine'] = obs['cytokine'].astype(str).map(normalize_cytokine)
    obs['rep'] = obs['rep'].astype(str)
    keys = pd.MultiIndex.from_frame(obs[['cytokine', 'rep']])
    codes, groups = pd.factorize(keys, sort=True)
    n_cells = np.bincount(codes, minlength=len(groups))
    count_sum = np.zeros((len(groups), source.n_vars), dtype=np.float64)
    condition_codes, conditions = pd.factorize(obs['cytokine'], sort=True)
    condition_n_cells = np.bincount(condition_codes, minlength=len(conditions))
    condition_detected = np.zeros((len(conditions), source.n_vars), dtype=np.int64)
    for start in range(0, len(rows), chunk_size):
        stop = min(start + chunk_size, len(rows))
        counts = sparse.csr_matrix(source.X[rows[start:stop], :], dtype=np.float64)
        if not np.isfinite(counts.data).all() or (counts.data < 0).any() or not np.allclose(counts.data, np.rint(counts.data)):
            raise ValueError('Mouse X must contain finite, nonnegative integer counts; logcounts are not valid edgeR input.')
        membership = sparse.csr_matrix((np.ones(stop - start), (codes[start:stop], np.arange(stop - start))), shape=(len(groups), stop - start))
        count_sum += (membership @ counts).toarray()
        condition_membership = sparse.csr_matrix((np.ones(stop - start), (condition_codes[start:stop], np.arange(stop - start))), shape=(len(conditions), stop - start))
        condition_detected += (condition_membership @ (counts > 0)).toarray().astype(np.int64)
    sample_obs = groups.to_frame(index=False)
    sample_obs.columns = ['cytokine', 'rep']
    sample_obs['celltype'] = celltype
    sample_obs['psbulk_n_cells'] = n_cells
    sample_obs.index = pd.Index([f'{celltype}__{c}__{r}' for c, r in groups], name='sample')
    var = source.var.copy()
    if not var.index.is_unique:
        raise ValueError('Mouse gene identifiers are not unique.')
    var['n_cells_by_counts'] = condition_detected.sum(axis=0)
    var['fraction_cells_detected'] = condition_detected.sum(axis=0) / len(rows)
    pdata = ad.AnnData(X=count_sum, obs=sample_obs, var=var)
    pdata.varm['fraction_cells_detected_by_cytokine'] = pd.DataFrame((condition_detected / condition_n_cells[:, None]).T, index=var.index, columns=conditions)
    return pdata


def check_pertpy_edger():
    """Check the Python interface and its embedded R before fitting any models."""
    try:
        from rpy2.robjects.packages import importr
        importr('edgeR')
    except Exception as exc:
        raise RuntimeError('pertpy EdgeR requires compatible rpy2 and R installations, with edgeR installed in that R library.') from exc
    import pertpy as pt
    pt.tl.EdgeR
    return {'backend': 'pertpy.tl.EdgeR'}

def run_mouse_edger(pdata, celltype, min_cells=10, min_replicates=2, min_fraction=0.05, min_count=5, fdr=0.05, min_logfc=0.25):
    """Fit each cytokine against PBS using the human screen's per-condition detection filter."""
    fractions = pdata.varm['fraction_cells_detected_by_cytokine']
    keep = pdata.obs['psbulk_n_cells'].to_numpy() >= min_cells
    subset = pdata[keep].copy()
    sizes = subset.obs.groupby('cytokine', observed=True)['rep'].nunique()
    levels = sorted(sizes[(sizes >= min_replicates) & (sizes.index != 'PBS')].index)
    if sizes.get('PBS', 0) < min_replicates or not levels:
        return pd.DataFrame(), {'celltype': celltype, 'status': 'insufficient_replicates', 'replicates': sizes.to_dict()}
    counts = np.asarray(subset.X)
    if not np.isfinite(counts).all() or (counts < 0).any() or not np.allclose(counts, np.rint(counts)):
        raise ValueError('edgeR requires unnormalized integer counts.')
    if (counts.sum(axis=1) == 0).any():
        raise ValueError('An edgeR sample has no counts.')
    from notebooks.figure_1_to_4.utils.edger_utils import run_edger_general
    results, genes_per_contrast = [], {}
    for cytokine in levels:
        # Human screen detection fractions are calculated before sample QC, separately in each arm.
        keep_gene = (fractions['PBS'] >= min_fraction) | (fractions[cytokine] >= min_fraction)
        contrast = subset[subset.obs['cytokine'].isin(['PBS', cytokine]), keep_gene.to_numpy()].copy()
        if not contrast.n_vars:
            continue
        contrast.obs = contrast.obs[['cytokine', 'rep', 'psbulk_n_cells']].copy()
        contrast.obs['cytokine'] = pd.Categorical(contrast.obs['cytokine'], categories=['PBS', cytokine])
        result = run_edger_general(contrast, contrast_col='cytokine', baseline='PBS', min_count=min_count, design='~cytokine')
        result = result.drop(columns='contrast', errors='ignore').rename(columns={'n_PBS_detected': 'n_pbs_detected', f'n_{cytokine}_detected': 'n_treated_detected'})
        result['n_pbs_replicates'] = int(sizes['PBS'])
        result['n_treated_replicates'] = int(sizes[cytokine])
        # The human screen applies no additional pseudobulk-count gate after its detection filter.
        result['comparison_supported'] = True
        result['fraction_cells_detected_pbs'] = result['gene'].map(fractions['PBS'])
        result['fraction_cells_detected_treated'] = result['gene'].map(fractions[cytokine])
        results.append(result)
        genes_per_contrast[cytokine] = contrast.n_vars
    if not results:
        return pd.DataFrame(), {'celltype': celltype, 'status': 'no_genes_passed'}
    results = pd.concat(results, ignore_index=True)
    results['celltype'] = celltype
    results['is_deg'] = (results['adj_p_value'] < fdr) & (results['log_fc'].abs() > min_logfc)
    results['gene'] = results['gene'].astype(str)
    audit = {'celltype': celltype, 'status': 'ok', 'n_genes': results['gene'].nunique(), 'n_genes_by_cytokine': genes_per_contrast, 'n_samples': int(sizes.loc[['PBS'] + levels].sum()), 'replicates': sizes.to_dict()}
    return results, audit


def cached_mouse_edger(path, result_path, root_dir, min_cells=10, min_replicates=2, min_fraction=0.05, min_count=5, overwrite=False, backend_info=None, pdata=None, validate_source=False, fdr=0.05, min_logfc=0.25):
    path, result_path = os.fspath(path), os.fspath(result_path)
    celltype = os.path.basename(path).removesuffix('_pseudobulk.h5ad')
    config_path = os.path.splitext(result_path)[0] + '.configuration.json'
    settings = {'min_cells': min_cells, 'min_replicates': min_replicates, 'min_fraction': min_fraction, 'min_count': min_count, 'design': '~cytokine', 'fdr': fdr, 'min_logfc': min_logfc}
    reusable = os.path.exists(result_path) and not overwrite
    if reusable:
        current = settings.copy()
        try:
            if validate_source:
                current['source'] = fingerprint(path, root_dir)
        except OSError as exc:
            warnings.warn(f'Cannot validate edgeR source ({exc}); reusing {os.path.basename(result_path)} because overwrite=False.', stacklevel=2)
        warn_cache_changes(result_path, current, configuration_path=config_path)
        result = pd.read_parquet(result_path)
        return result, {'celltype': celltype, 'status': 'cached', 'n_result_rows': len(result)}
    print(f'Running edgeR: {celltype}', flush=True)
    pdata = ad.read_h5ad(path) if pdata is None else pdata
    result, audit = run_mouse_edger(pdata, celltype, min_cells=min_cells, min_replicates=min_replicates, min_fraction=min_fraction, min_count=min_count, fdr=fdr, min_logfc=min_logfc)
    if not result.empty:
        if backend_info is None:
            backend_info = check_pertpy_edger()
        configuration = {'source': fingerprint(path, root_dir), **settings, **backend_info}
        save_table(result, result_path)
        save_json(configuration, config_path)
    else:
        # A newly unsupported cell type must not retain results from the old input.
        for output in [result_path, config_path]:
            try:
                os.remove(output)
            except FileNotFoundError:
                pass
    return result, audit


def load_homology(path, selected_path, host='https://www.ensembl.org', download=True, trust_env=True):
    """Cache the BioMart response locally; preserve the original symbol mapping policy."""
    path, selected_path = os.fspath(path), os.fspath(selected_path)
    if not os.path.exists(path):
        if not download:
            raise FileNotFoundError(f'Run the homology download cell first: {path}')
        import requests
        query = '<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE Query><Query virtualSchemaName="default" formatter="TSV" header="1" uniqueRows="1" datasetConfigVersion="0.6"><Dataset name="hsapiens_gene_ensembl" interface="default"><Attribute name="ensembl_gene_id"/><Attribute name="external_gene_name"/><Attribute name="mmusculus_homolog_ensembl_gene"/><Attribute name="mmusculus_homolog_associated_gene_name"/></Dataset></Query>'
        session = requests.Session()
        session.trust_env = trust_env
        response = session.get(host.rstrip('/') + '/biomart/martservice', params={'query': query}, timeout=120)
        response.raise_for_status()
        raw = pd.read_csv(io.StringIO(response.text), sep='\t')
        required = ['Gene stable ID', 'Gene name', 'Mouse gene stable ID', 'Mouse gene name']
        if not set(required).issubset(raw.columns):
            raise ValueError(f'Unexpected BioMart response: {response.text[:200]}')
        with open(path, 'w', encoding='utf-8') as handle:
            handle.write(response.text)
        save_json({'host': host, 'downloaded_utc': datetime.now(timezone.utc).isoformat(), 'query': query, 'mapping_policy': 'first row per human symbol, then last human symbol per mouse symbol, matching the original helper'}, os.path.splitext(path)[0] + '.metadata.json')
    raw = pd.read_csv(path, sep='\t').rename(columns={'Gene name': 'gene_human', 'Mouse gene name': 'gene_mouse'})
    valid = raw.dropna(subset=['gene_human', 'gene_mouse']).copy()
    selected = valid.drop_duplicates('gene_human', keep='first').drop_duplicates('gene_mouse', keep='last')
    unchanged = os.path.exists(selected_path) and pd.read_parquet(selected_path).reset_index(drop=True).astype(str).equals(selected.reset_index(drop=True).astype(str))
    if not unchanged:
        save_table(selected, selected_path)
    return selected.set_index('gene_mouse')['gene_human']


def map_mouse_profiles(frame, homology):
    mapped = frame.index.map(homology)
    frame = frame.loc[mapped.notna()].copy()
    frame.index = pd.Index(mapped[mapped.notna()], name='gene')
    if not frame.index.is_unique:
        raise ValueError('Homology mapping produced duplicate human gene symbols.')
    return frame


def shared_gene_profiles(human, mouse):
    """Use one complete homolog panel across all retained human and mouse samples."""
    human = human.replace([np.inf, -np.inf], np.nan).dropna(axis=1, how='all')
    mouse = mouse.replace([np.inf, -np.inf], np.nan).dropna(axis=1, how='all')
    genes = human.index.intersection(mouse.index, sort=False)
    return pd.concat([human.loc[genes].add_prefix('human:'), mouse.loc[genes].add_prefix('mouse:')], axis=1).dropna(axis=0, how='any')


def read_human_profiles(path, celltype, normalize_cytokine):
    """Read only one cell type from the wide saved human tables."""
    file = pq.ParquetFile(path)
    selected = []
    for name in file.schema.names:
        try:
            key = ast.literal_eval(name)
        except (ValueError, SyntaxError):
            continue
        if isinstance(key, tuple) and key[0] == celltype:
            selected.append(name)
    if not selected:
        return None
    metadata = json.loads(file.schema_arrow.metadata[b'pandas'])
    index_columns = [name for name in metadata['index_columns'] if isinstance(name, str)]
    frame = file.read(columns=selected + index_columns).to_pandas()
    frame = frame.xs(celltype, axis=1, level=0)
    tuples = [(normalize_cytokine(key[0]), *key[1:]) for key in frame.columns] if isinstance(frame.columns, pd.MultiIndex) else None
    if tuples is not None:
        frame.columns = pd.MultiIndex.from_tuples(tuples, names=frame.columns.names)
    else:
        frame.columns = frame.columns.map(normalize_cytokine)
    if not frame.index.is_unique or not frame.columns.is_unique:
        raise ValueError('Human profiles have duplicate genes or sample columns.')
    return frame


def correlate_profiles(frame, method='pearson', min_genes=3):
    frame = frame.replace([np.inf, -np.inf], np.nan)
    correlations = frame.corr(method=method, min_periods=min_genes)
    finite = frame.notna().to_numpy(dtype=np.int32)
    n_genes = finite.T @ finite
    rows = []
    for i, left in enumerate(frame.columns):
        for j in range(i + 1, len(frame.columns)):
            right = frame.columns[j]
            n = int(n_genes[i, j])
            correlation = correlations.iat[i, j]
            species1, sample1 = left.split(':', 1)
            species2, sample2 = right.split(':', 1)
            comparison = f'{species1}_vs_{species2}' if species1 == species2 else 'human_vs_mouse'
            rows.append({'sample1': sample1, 'sample2': sample2, 'species1': species1, 'species2': species2,
                'comparison': comparison, 'correlation': correlation, 'num_genes': n, 'method': method})
    return pd.DataFrame(rows)


def read_human_degs(celltype, folder, normalize_cytokine):
    fc = read_human_profiles(os.path.join(folder, 'EdgeR_Log2FC.parquet'), celltype, normalize_cytokine)
    padj = read_human_profiles(os.path.join(folder, 'EdgeR_Padj.parquet'), celltype, normalize_cytokine)
    if fc is None or padj is None:
        return None
    fc = fc.rename_axis(index='gene', columns='cytokine')
    padj = padj.rename_axis(index='gene', columns='cytokine')
    return fc.stack().rename('log_fc').to_frame().join(padj.stack().rename('adj_p_value')).reset_index()