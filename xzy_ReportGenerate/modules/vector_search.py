"""Use indexed ANN where supported; retain exact search for older dense vectors."""
import os


def search_vectors(client, index, field, vector, size, source_fields):
    if size < 1:
        raise ValueError('检索数量必须为正数')
    mode = os.environ.get('RG_VECTOR_SEARCH', 'auto')
    if mode not in {'auto', 'exact'}:
        raise ValueError('RG_VECTOR_SEARCH 必须为 auto 或 exact')
    cache = getattr(client, '_rg_vector_index_cache', None)
    if cache is None:
        cache = {}
        client._rg_vector_index_cache = cache
    key = (index, field)
    if mode == 'auto' and key not in cache:
        mapping = client.indices.get_mapping(index=index)
        cache[key] = all(info.get('mappings', {}).get('properties', {}).get(field, {}).get('index', False)
                         for info in mapping.values())
    if mode == 'auto' and cache[key]:
        body = {'size': size, 'knn': {'field': field, 'query_vector': vector,
                'k': size, 'num_candidates': min(10000, max(100, size * 4))}, '_source': source_fields}
    else:
        body = {'size': size, 'query': {'script_score': {'query': {'exists': {'field': field}},
                'script': {'source': f"cosineSimilarity(params.query_vector, '{field}') + 1.0",
                           'params': {'query_vector': vector}}}}, '_source': source_fields}
    return client.search(index=index, body=body)
