import { getApiData } from '../../lib/ssot';
import { ApiReferenceClient } from './api-reference-client';

export function ApiReference({
  defaultScope = 'all',
}: {
  defaultScope?: 'all' | 'top-level' | 'submodules';
}) {
  const data = getApiData();
  return <ApiReferenceClient data={data} defaultScope={defaultScope} />;
}
