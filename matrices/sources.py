"""The 30 public data sets of data/sources.json, as matrices with one row for each example. Labels are not used."""
import bz2
import gzip
import io
import json
import re
import tarfile
import zipfile
from urllib.parse import unquote

import numpy as np
from scipy import sparse
from sklearn.datasets import load_svmlight_file

from experiments.common import DATA

RAW = DATA / 'raw'
SOURCES = json.loads((DATA / 'sources.json').read_text(encoding='utf8'))
TEXT = ('E2006-tfidf', 'Enron', 'news20.binary', 'sector')      # sparse data that are scaled to unit rows


def file_name(name):
    """The name in the address, or the name in data/sources.json if two data sets have the same one"""
    source = SOURCES[name]
    return source.get('file', unquote(source['url'].rsplit('/', 1)[1]))


def sparse_rows(rows):
    """Sparse matrix from a list of (column, value) pairs for each row, columns starting at 0"""
    ends = np.cumsum([0] + [len(row) for row in rows])
    columns, values = zip(*(pair for row in rows for pair in row))
    return sparse.csr_matrix((np.array(values, float), np.array(columns), ends))


def load(name, raw=RAW):
    """The feature matrix of a data set, sparse if the file is in the LIBSVM format or has word counts, and dense otherwise.
    Rows without entries are left out, except in w8a."""
    file, source = raw / file_name(name), SOURCES[name]
    if name in ('MNIST', 'Fashion-MNIST'):
        with gzip.open(file) as f:
            X = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784)
    elif name == 'Enron':                               # three numbers in the header, then lines "document word count"
        with gzip.open(file, 'rt') as f:
            documents, words, _ = (int(f.readline()) for _ in range(3))
            entries = np.loadtxt(f, dtype=np.int64)
        X = sparse.csr_matrix((entries[:, 2].astype(float), (entries[:, 0] - 1, entries[:, 1] - 1)), (documents, words))
    elif name == 'protein':                             # the file has blanks after some of the colons
        with bz2.open(file, 'rt') as f:
            pairs = [[field.split(':') for field in re.sub(r':\s+', ':', line).split()[1:]] for line in f]
        X = sparse_rows([[(int(j) - 1, float(x)) for j, x in row] for row in pairs])
    elif name == 'sector':                              # lines "document label word count word count ..."
        with bz2.open(file, 'rt') as f:
            fields = [line.split()[2:] for line in f]
        X = sparse_rows([[(int(j), float(x)) for j, x in zip(row[::2], row[1::2])] for row in fields])
        X.sum_duplicates()
    elif name == 'HAR':                                 # training and test examples
        with zipfile.ZipFile(file) as outer, zipfile.ZipFile(io.BytesIO(outer.read('UCI HAR Dataset.zip'))) as inner:
            X = np.concatenate([np.loadtxt(io.BytesIO(inner.read(f'UCI HAR Dataset/{part}/X_{part}.txt'))) for part in ('train', 'test')])
    elif name == 'Twitter':                             # the last column is the response
        with zipfile.ZipFile(file) as outer, tarfile.open(fileobj=io.BytesIO(outer.read('regression.tar.gz'))) as inner:
            X = np.loadtxt(inner.extractfile('./regression/Twitter/Twitter.data'), delimiter=',')[:, :-1]
    elif name == 'MiniBooNE':                           # the first line has the numbers of examples in the two classes
        with zipfile.ZipFile(file) as outer:
            X = np.loadtxt(io.BytesIO(outer.read('MiniBooNE_PID.txt')), skiprows=1)
    else:
        X = sparse.csr_matrix(load_svmlight_file(str(file))[0])
    assert X.shape[0] == source['rows'], f'{name}: {X.shape[0]} rows instead of {source["rows"]}'
    if source['empty_rows'] and name != 'w8a':
        X = X[np.flatnonzero(X.getnnz(axis=1) > 0)]
    return X


def standardize(X):
    """Leaves out constant features and gives the others mean zero and variance one"""
    X = X[:, X.std(axis=0) > 0]
    return (X - X.mean(axis=0)) / X.std(axis=0)


def unit_rows(X):
    lengths = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    return sparse.csr_matrix(sparse.diags(1. / lengths) @ X)


def dense_features(name, raw=RAW):
    X = load(name, raw)
    return X.toarray() if sparse.issparse(X) else X.astype(float)
