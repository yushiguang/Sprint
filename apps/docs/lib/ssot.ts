import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { parse as parseYaml } from 'yaml';

export type ModuleLayer = 'foundation' | 'runtime' | 'domain' | 'integration' | 'workflow';
export type CapabilityStatus = 'shipped' | 'pilot-pending' | 'experimental' | 'proposal';
export type InvariantSeverity = 'critical' | 'high';
export type InvariantEnforcement = 'pytest' | 'static' | 'both';

export interface SSOTModule {
  id: string;
  name: string;
  description: string;
  layer: ModuleLayer;
  likec4Id: string;
  paths: string[];
  publicModules: string[];
  allowedDependencies: string[];
  primaryTests: string[];
  capabilityIds: string[];
  invariantIds: string[];
}

export interface SSOTInvariant {
  id: string;
  title: string;
  severity: InvariantSeverity;
  statement: string;
  rationale: string;
  affectedModules: string[];
  enforcementType: InvariantEnforcement;
  verificationTests: string[];
  staticChecks: string[];
}

export interface SSOTCapability {
  id: string;
  name: string;
  status: CapabilityStatus;
  moduleIds: string[];
  verificationTests: string[];
  notes: string;
}

export interface ApiParameter {
  name: string;
  annotation: string | null;
  default: string | null;
  kind: string;
}

export interface ApiField {
  annotation: string | null;
  default: string | null;
}

export interface ApiMethod {
  signature: string;
  returns: string | null;
  summary: string;
  parameters: ApiParameter[];
}

export interface ApiSymbol {
  name: string;
  scope: string;
  kind: 'class' | 'function' | 'attribute';
  canonicalPath: string;
  sourcePath: string;
  summary: string;
  bases: string[];
  isDataclass: boolean;
  isEnum: boolean;
  fields: Record<string, ApiField>;
  methods: Record<string, ApiMethod>;
  signature?: string;
  returns?: string | null;
  parameters?: ApiParameter[];
  value?: string | null;
  annotation?: string | null;
}

export interface ApiSubmodule {
  name: string;
  sourcePath: string;
  exports: string[];
  symbols: ApiSymbol[];
}

export interface SSOTApiData {
  packageName: string;
  topLevelExports: string[];
  topLevelSymbols: ApiSymbol[];
  submodules: ApiSubmodule[];
}

export interface WireTypeEntry {
  wireId: string;
  kind: string;
  module: string;
  name: string;
  fields: string[];
}

export interface SSOTWireTypesData {
  packageName: string;
  wirePackage: string;
  schemaVersion: number;
  typeTag: string;
  objectRefPrefix: string;
  allowedBuiltinTypes: string[];
  externalTypes: string[];
  requiredRootKeys: string[];
  rootMapKeys: string[];
  optionalRootMapKeys: string[];
  typeTags: string[];
  wireTypes: WireTypeEntry[];
}

export interface SSOTSummary {
  moduleCount: number;
  fileCount: number;
  invariantCount: number;
  capabilityCount: number;
  topLevelExportCount: number;
  submoduleCount: number;
  wireTypeCount: number;
}

const MODULE_LAYER_ORDER: ModuleLayer[] = [
  'foundation',
  'runtime',
  'domain',
  'integration',
  'workflow',
];

function getRepoRoot(): string {
  const candidates = [
    resolve(process.cwd(), '../..'),
    process.cwd(),
  ];
  for (const dir of candidates) {
    if (existsSync(resolve(dir, 'architecture/generated/agent-index.json'))) {
      return dir;
    }
  }
  throw new Error(
    `Unable to locate architecture/generated/agent-index.json from cwd=${process.cwd()}`,
  );
}

function readJson<T>(relativePath: string): T {
  const fullPath = resolve(getRepoRoot(), relativePath);
  return JSON.parse(readFileSync(fullPath, 'utf8')) as T;
}

function readYaml<T>(relativePath: string): T {
  const fullPath = resolve(getRepoRoot(), relativePath);
  return parseYaml(readFileSync(fullPath, 'utf8')) as T;
}

interface RawAgentIndex {
  modules: Record<string, {
    name: string;
    layer: ModuleLayer;
    likec4_id: string;
    paths: string[];
    public_modules: string[];
    allowed_dependencies: string[];
    primary_tests: string[];
    capability_ids: string[];
    invariant_ids: string[];
  }>;
  summary: {
    module_count: number;
    file_count: number;
    invariant_count: number;
    capability_count: number;
    top_level_export_count: number;
  };
}

interface RawModulesYaml {
  modules: Array<{
    id: string;
    description: string;
  }>;
}

interface RawInvariantsYaml {
  invariants: Array<{
    id: string;
    title: string;
    severity: InvariantSeverity;
    statement: string;
    rationale: string;
    affected_modules: string[];
    enforcement_type: InvariantEnforcement;
    verification_tests?: string[];
    static_checks?: string[];
  }>;
}

interface RawCapabilitiesYaml {
  capabilities: Array<{
    id: string;
    name: string;
    status: CapabilityStatus;
    module_ids: string[];
    verification_tests?: string[];
    notes: string;
  }>;
}

interface RawSymbol {
  kind: 'class' | 'function' | 'attribute';
  canonical_path: string;
  source_path: string;
  summary?: string;
  bases?: string[];
  is_dataclass?: boolean;
  is_enum?: boolean;
  fields?: Record<string, ApiField>;
  methods?: Record<string, ApiMethod>;
  signature?: string;
  returns?: string | null;
  parameters?: ApiParameter[];
  value?: string | null;
  annotation?: string | null;
}

interface RawApiSnapshot {
  package: string;
  exports: string[];
  public_symbols: Record<string, RawSymbol>;
  submodules: Record<string, {
    source_path: string;
    exports: string[];
    symbols: Record<string, RawSymbol>;
  }>;
}

interface RawWireTypes {
  package: string;
  wire_package: string;
  schema_version: number;
  type_tag: string;
  object_ref_prefix: string;
  allowed_builtin_types: string[];
  external_types: string[];
  required_root_keys: string[];
  root_map_keys: string[];
  optional_root_map_keys: string[];
  type_tags: string[];
  wire_types: Record<string, {
    kind: string;
    module: string;
    name: string;
    fields?: string[];
  }>;
}

function normalizeSymbol(name: string, scope: string, raw: RawSymbol): ApiSymbol {
  return {
    name,
    scope,
    kind: raw.kind,
    canonicalPath: raw.canonical_path,
    sourcePath: raw.source_path,
    summary: (raw.summary ?? '').trim(),
    bases: raw.bases ?? [],
    isDataclass: Boolean(raw.is_dataclass),
    isEnum: Boolean(raw.is_enum),
    fields: raw.fields ?? {},
    methods: raw.methods ?? {},
    signature: raw.signature,
    returns: raw.returns,
    parameters: raw.parameters,
    value: raw.value,
    annotation: raw.annotation,
  };
}

export function getModulesData(): SSOTModule[] {
  const index = readJson<RawAgentIndex>('architecture/generated/agent-index.json');
  const modulesYaml = readYaml<RawModulesYaml>('architecture/registry/modules.yaml');
  const descById = new Map(modulesYaml.modules.map((m) => [m.id, m.description.trim()]));

  const orderIndex = new Map(MODULE_LAYER_ORDER.map((l, i) => [l, i]));
  return Object.entries(index.modules)
    .map(([id, m]) => ({
      id,
      name: m.name,
      description: descById.get(id) ?? '',
      layer: m.layer,
      likec4Id: m.likec4_id,
      paths: m.paths,
      publicModules: m.public_modules,
      allowedDependencies: m.allowed_dependencies,
      primaryTests: m.primary_tests,
      capabilityIds: m.capability_ids,
      invariantIds: m.invariant_ids,
    }))
    .sort((a, b) => {
      const layerDiff = (orderIndex.get(a.layer) ?? 99) - (orderIndex.get(b.layer) ?? 99);
      if (layerDiff !== 0) return layerDiff;
      return a.id.localeCompare(b.id);
    });
}

export function getInvariantsData(): SSOTInvariant[] {
  const raw = readYaml<RawInvariantsYaml>('architecture/registry/invariants.yaml');
  return raw.invariants.map((inv) => ({
    id: inv.id,
    title: inv.title,
    severity: inv.severity,
    statement: inv.statement.trim(),
    rationale: inv.rationale.trim(),
    affectedModules: inv.affected_modules,
    enforcementType: inv.enforcement_type,
    verificationTests: inv.verification_tests ?? [],
    staticChecks: inv.static_checks ?? [],
  }));
}

export function getCapabilitiesData(): SSOTCapability[] {
  const raw = readYaml<RawCapabilitiesYaml>('architecture/registry/capabilities.yaml');
  return raw.capabilities.map((cap) => ({
    id: cap.id,
    name: cap.name,
    status: cap.status,
    moduleIds: cap.module_ids,
    verificationTests: cap.verification_tests ?? [],
    notes: cap.notes.trim(),
  }));
}

export function getApiData(): SSOTApiData {
  const raw = readJson<RawApiSnapshot>('architecture/generated/api-snapshot.json');
  const topLevelSymbols = raw.exports
    .filter((name) => name in raw.public_symbols)
    .map((name) => normalizeSymbol(name, raw.package, raw.public_symbols[name]));

  const submodules = Object.entries(raw.submodules)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([name, mod]) => ({
      name,
      sourcePath: mod.source_path,
      exports: mod.exports,
      symbols: mod.exports
        .filter((symName) => symName in mod.symbols)
        .map((symName) => normalizeSymbol(symName, name, mod.symbols[symName])),
    }));

  return {
    packageName: raw.package,
    topLevelExports: raw.exports,
    topLevelSymbols,
    submodules,
  };
}

export function getWireTypesData(): SSOTWireTypesData {
  const raw = readJson<RawWireTypes>('architecture/generated/wire-types-v1.json');
  const wireTypes = Object.entries(raw.wire_types)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([wireId, entry]) => ({
      wireId,
      kind: entry.kind,
      module: entry.module,
      name: entry.name,
      fields: entry.fields ?? [],
    }));

  return {
    packageName: raw.package,
    wirePackage: raw.wire_package,
    schemaVersion: raw.schema_version,
    typeTag: raw.type_tag,
    objectRefPrefix: raw.object_ref_prefix,
    allowedBuiltinTypes: raw.allowed_builtin_types,
    externalTypes: raw.external_types,
    requiredRootKeys: raw.required_root_keys,
    rootMapKeys: raw.root_map_keys,
    optionalRootMapKeys: raw.optional_root_map_keys,
    typeTags: raw.type_tags,
    wireTypes,
  };
}

export function getSSOTSummary(): SSOTSummary {
  const index = readJson<RawAgentIndex>('architecture/generated/agent-index.json');
  const api = readJson<RawApiSnapshot>('architecture/generated/api-snapshot.json');
  const wire = readJson<RawWireTypes>('architecture/generated/wire-types-v1.json');
  return {
    moduleCount: index.summary.module_count,
    fileCount: index.summary.file_count,
    invariantCount: index.summary.invariant_count,
    capabilityCount: index.summary.capability_count,
    topLevelExportCount: index.summary.top_level_export_count,
    submoduleCount: Object.keys(api.submodules).length,
    wireTypeCount: Object.keys(wire.wire_types).length,
  };
}
