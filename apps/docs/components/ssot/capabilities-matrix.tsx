import {
  getCapabilitiesData,
  getModulesData,
  type CapabilityStatus,
} from '../../lib/ssot';
import { CapabilitiesMatrixClient } from './capabilities-matrix-client';

export function CapabilitiesMatrix({
  defaultStatus = 'all',
}: {
  defaultStatus?: 'all' | CapabilityStatus;
}) {
  const capabilities = getCapabilitiesData();
  const moduleIds = getModulesData().map((m) => m.id);
  return (
    <CapabilitiesMatrixClient
      capabilities={capabilities}
      moduleIds={moduleIds}
      defaultStatus={defaultStatus}
    />
  );
}
