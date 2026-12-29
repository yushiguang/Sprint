import { getWireTypesData } from '../../lib/ssot';
import { WireTypesSummaryClient } from './wire-types-summary-client';

export function WireTypesSummary({
  defaultExpanded = true,
}: {
  defaultExpanded?: boolean;
}) {
  const data = getWireTypesData();
  return <WireTypesSummaryClient data={data} defaultExpanded={defaultExpanded} />;
}
