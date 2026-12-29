import {
  getInvariantsData,
  getModulesData,
  type InvariantSeverity,
} from '../../lib/ssot';
import { InvariantsCatalogClient } from './invariants-catalog-client';

export function InvariantsCatalog({
  defaultSeverity = 'all',
}: {
  defaultSeverity?: 'all' | InvariantSeverity;
}) {
  const invariants = getInvariantsData();
  const moduleIds = getModulesData().map((m) => m.id);
  return (
    <InvariantsCatalogClient
      invariants={invariants}
      moduleIds={moduleIds}
      defaultSeverity={defaultSeverity}
    />
  );
}
