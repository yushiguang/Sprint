import { getModulesData, type ModuleLayer } from '../../lib/ssot';
import { ModulesDirectoryClient } from './modules-directory-client';

export function ModulesDirectory({ layer = 'all' }: { layer?: 'all' | ModuleLayer }) {
  const modules = getModulesData();
  return <ModulesDirectoryClient modules={modules} defaultLayer={layer} />;
}
