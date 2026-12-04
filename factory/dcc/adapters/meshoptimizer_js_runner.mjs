// Evaluation-only, index-only adapter for the pinned official meshoptimizer JS/WASM.
import fs from 'node:fs';
import crypto from 'node:crypto';
import {fileURLToPath} from 'node:url';
import path from 'node:path';

const LIBRARY_SHA = 'c77634874ca565e1445bbb140c1a626ae8f4c71d7fa69e332806955fb1337824';
const PACKAGE_SHA = '25ab31c7544e8f8d05dbdb3955cd89189dcaea860039538c348295df2bb6effb';
const hash = b => crypto.createHash('sha256').update(b).digest('hex');
const need = (ok, why) => { if (!ok) throw new Error(why); };
const integer = (n, min = 0) => Number.isSafeInteger(n) && n >= min;
const exactKeys = (obj, keys) => Object.keys(obj).sort().join('|') === [...keys].sort().join('|');

function decode(raw) {
    need(raw.length >= 28 && raw.readUInt32LE(0) === 0x46546c67 && raw.readUInt32LE(4) === 2 && raw.readUInt32LE(8) === raw.length, 'invalid GLB header');
    const chunks = [];
    for (let offset = 12; offset < raw.length;) {
        need(offset + 8 <= raw.length, 'invalid GLB chunk');
        const size = raw.readUInt32LE(offset), type = raw.readUInt32LE(offset + 4);
        need(size % 4 === 0 && offset + 8 + size <= raw.length, 'invalid GLB chunk length');
        chunks.push({type, bytes: raw.subarray(offset + 8, offset + 8 + size)});
        offset += 8 + size;
    }
    need(chunks.length === 2 && chunks[0].type === 0x4e4f534a && chunks[1].type === 0x004e4942, 'only JSON plus BIN GLB supported');
    return {doc: JSON.parse(chunks[0].bytes.toString('utf8')), bin: chunks[1].bytes};
}

function readAccessor(doc, bin, index, width, components) {
    need(integer(index) && index < doc.accessors.length, 'accessor index out of bounds');
    const a = doc.accessors[index];
    need(!a.sparse && !a.normalized && integer(a.count, 1) && a.type === ({1:'SCALAR', 2:'VEC2', 3:'VEC3'})[width] && components.includes(a.componentType), 'unsupported accessor');
    need(integer(a.bufferView) && a.bufferView < doc.bufferViews.length, 'missing accessor bufferView');
    const v = doc.bufferViews[a.bufferView], bytes = ({5121:1,5123:2,5125:4,5126:4})[a.componentType];
    const stride = v.byteStride ?? width * bytes, start = a.byteOffset ?? 0, base = v.byteOffset ?? 0;
    need(v.buffer === 0 && integer(v.byteLength, 1) && integer(base) && base + v.byteLength <= doc.buffers[0].byteLength && integer(start) && integer(stride, width * bytes) && stride % bytes === 0 && (base + start) % bytes === 0 && start + (a.count - 1) * stride + width * bytes <= v.byteLength, 'accessor range/stride invalid');
    const result = a.componentType === 5126 ? new Float32Array(a.count * width) : new Uint32Array(a.count * width);
    const method = ({5121:'readUInt8',5123:'readUInt16LE',5125:'readUInt32LE',5126:'readFloatLE'})[a.componentType];
    for (let i = 0; i < a.count; i++) for (let j = 0; j < width; j++) {
        const value = bin[method](base + start + i * stride + j * bytes);
        need(Number.isFinite(value), 'nonfinite attribute');
        result[i * width + j] = value;
    }
    return result;
}

export function validateIndices(indices, positions, context = 'unspecified') {
    need(indices instanceof Uint32Array && indices.length > 0 && indices.length % 3 === 0, 'invalid output index shape');
    const seen = new Map(), count = positions.length / 3, pairs = [], detailLimit = 256;
    let totalPairCount = 0;
    for (let i = 0; i < indices.length; i += 3) {
        const a = indices[i], b = indices[i + 1], c = indices[i + 2];
        need(a < count && b < count && c < count, 'index out of range');
        need(a !== b && b !== c && a !== c, 'degenerate triangle indices');
        const ab = [0,1,2].map(k => positions[b*3+k]-positions[a*3+k]);
        const ac = [0,1,2].map(k => positions[c*3+k]-positions[a*3+k]);
        const cross = [ab[1]*ac[2]-ab[2]*ac[1],ab[2]*ac[0]-ab[0]*ac[2],ab[0]*ac[1]-ab[1]*ac[0]];
        need(cross.some(v => v !== 0), 'degenerate triangle area');
        const key = [a,b,c].sort((x,y)=>x-y).join(',');
        const row = i / 3;
        if (!seen.has(key)) { seen.set(key,row); continue; }
        const prior = seen.get(key);
        const group = typeof prior === 'number' ? {count:1, rows:[prior]} : prior;
        totalPairCount += group.count;
        for (const previous of group.rows) {
            if (pairs.length === detailLimit) break;
            pairs.push({rows:[previous,row], source_vertex_triples:[
                Array.from(indices.subarray(previous*3,previous*3+3)), [a,b,c]]});
        }
        group.count++;
        // Keep bounded examples per repeated group, not O(n^2) pair state.
        if (group.rows.length < detailLimit && pairs.length < detailLimit) group.rows.push(row);
        seen.set(key,group);
    }
    if (totalPairCount) {
        const error = new Error('duplicate triangle');
        error.diagnostic = {schema:'af-meshoptimizer-js-index-refusal/1',status:'REFUSED',acceptance_gate:false,
            context,duplicate_kind:'SAME_UNORDERED_SOURCE_VERTEX_INDICES',
            total_pair_count:totalPairCount,reported_pair_count:pairs.length,truncated:totalPairCount>pairs.length,
            pairs,what_this_does_not_measure:'Geometrically coincident triangles with different render indices.'};
        throw error;
    }
}

export function validateGeometricTopology(indices, positions, context = 'unspecified', affectedRows = null) {
    // Exact numeric float32 position equality; JS string conversion canonicalizes
    // signed zero. Attribute/UV wedges remain separate in the actual output.
    need(positions instanceof Float32Array && positions.length % 3 === 0 &&
         Array.from(positions).every(Number.isFinite), 'nonfinite geometric positions');
    const labels = new Uint32Array(positions.length/3), points = new Map(), representatives = [];
    for (let v=0;v<labels.length;v++) {
        const key = `${positions[v*3]},${positions[v*3+1]},${positions[v*3+2]}`;
        if (!points.has(key)) { points.set(key,points.size); representatives.push(v); }
        labels[v] = points.get(key);
    }
    const edges = new Map(), faces = new Map(), duplicatePairs = [], degenerateRows = [], limit = 256;
    let duplicateCount=0, degenerateCount=0;
    const edgeKey = (a,b) => a<b ? `${a},${b}` : `${b},${a}`;
    for(let i=0;i<indices.length;i+=3) {
        const raw=[indices[i],indices[i+1],indices[i+2]], welded=raw.map(v=>labels[v]), row=i/3;
        need(raw.every(v=>integer(v) && v<labels.length), 'geometric index out of range');
        const ab=[0,1,2].map(k=>positions[raw[1]*3+k]-positions[raw[0]*3+k]);
        const ac=[0,1,2].map(k=>positions[raw[2]*3+k]-positions[raw[0]*3+k]);
        if (welded[0]===welded[1] || welded[1]===welded[2] || welded[0]===welded[2] ||
            (ab[1]*ac[2]-ab[2]*ac[1]===0 && ab[2]*ac[0]-ab[0]*ac[2]===0 && ab[0]*ac[1]-ab[1]*ac[0]===0)) {
            degenerateCount++;
            if(affectedRows) affectedRows.add(row);
            if(degenerateRows.length<limit) degenerateRows.push({row,source_vertex_triple:raw});
        }
        const faceKey=[...welded].sort((a,b)=>a-b).join(',');
        if (faces.has(faceKey)) {
            const prior=faces.get(faceKey);
            if(affectedRows) {affectedRows.add(prior.first);affectedRows.add(row);}
            duplicateCount+=prior.count; prior.count++;
            if(duplicatePairs.length<limit) duplicatePairs.push({rows:[prior.first,row],source_vertex_triples:[Array.from(indices.subarray(prior.first*3,prior.first*3+3)),raw]});
        } else faces.set(faceKey,{first:row,count:1});
        for(const [a,b] of [[welded[0],welded[1]],[welded[1],welded[2]],[welded[2],welded[0]]]) {
            const key=edgeKey(a,b); edges.set(key,(edges.get(key)??0)+1);
        }
    }
    const overused = [], selected = new Map();
    let boundaryCount=0, overusedCount=0;
    for(const [key,count] of edges) {
        if(count===1) boundaryCount++;
        if(count>2) {
            overusedCount++;
            if(overused.length<limit) {
                const endpoints=key.split(',').map(Number).map(id=>Array.from(positions.subarray(representatives[id]*3,representatives[id]*3+3)));
                const item={positions:endpoints,incident_face_count:count,source_face_rows:[],source_vertex_triples:[],rows_truncated:count>16};
                overused.push(item); selected.set(key,item);
            }
        }
    }
    const counts={geometric_edges:edges.size,boundary_edges:boundaryCount,overused_edges:overusedCount,
        duplicate_face_pairs:duplicateCount,degenerate_faces:degenerateCount};
    if(overusedCount || duplicateCount || degenerateCount) {
        for(let i=0;i<indices.length;i+=3) {
            const raw=[indices[i],indices[i+1],indices[i+2]], w=raw.map(v=>labels[v]);
            for(const [a,b] of [[w[0],w[1]],[w[1],w[2]],[w[2],w[0]]]) {
                const key=edgeKey(a,b),item=selected.get(key);
                if(affectedRows && edges.get(key)>2) affectedRows.add(i/3);
                if(item && item.source_face_rows.length<16) { item.source_face_rows.push(i/3); item.source_vertex_triples.push(raw); }
            }
        }
        const error=new Error('geometric topology refused: '+JSON.stringify(counts));
        error.diagnostic={schema:'af-meshoptimizer-js-geometric-refusal/1',status:'REFUSED',acceptance_gate:false,
            context,equivalence:'EXACT_FINITE_POSITION_SIGNED_ZERO_EQUAL',counts,
            overused_edges:overused,duplicate_face_examples:duplicatePairs,degenerate_faces:degenerateRows,
            truncated:overusedCount>overused.length || duplicateCount>duplicatePairs.length || degenerateCount>degenerateRows.length,
            what_this_does_not_measure:'Self-intersections, bow-tie vertices, winding consistency or visual fidelity. Open boundaries are allowed.'};
        throw error;
    }
    return counts;
}

function uvSign(uv, a, b, c) {
    const left=(uv[b*2]-uv[a*2])*(uv[c*2+1]-uv[a*2+1]);
    const right=(uv[b*2+1]-uv[a*2+1])*(uv[c*2]-uv[a*2]);
    const area=left-right;
    // A conservative roundoff bound, not a geometric small-area tolerance.
    if (Math.abs(area)>8*Number.EPSILON*(Math.abs(left)+Math.abs(right))) return {sign:Math.sign(area),area};
    // Every finite float32 is an exact integer multiple of 2^-149. Resolve
    // cancellation/zero exactly instead of classifying a tiny UV face as zero.
    const bytes=new ArrayBuffer(4), f=new Float32Array(bytes), u=new Uint32Array(bytes);
    const units=value=>{
        f[0]=value;
        const bits=u[0], exponent=(bits>>>23)&255, mantissa=bits&0x7fffff;
        const magnitude=exponent ? BigInt(mantissa+0x800000)<<BigInt(exponent-1) : BigInt(mantissa);
        return bits>>>31 ? -magnitude : magnitude;
    };
    const ax=units(uv[a*2]), ay=units(uv[a*2+1]);
    const exact=(units(uv[b*2])-ax)*(units(uv[c*2+1])-ay)-(units(uv[b*2+1])-ay)*(units(uv[c*2])-ax);
    return {sign:exact<0n ? -1 : exact>0n ? 1 : 0,area};
}

export function validateUVOrientation(sourceIndices, outputIndices, uv, context='output') {
    need(uv instanceof Float32Array && uv.length>0 && uv.length%2===0 && uv.every(Number.isFinite), 'finite float32 UV rows required');
    for(const indices of [sourceIndices,outputIndices]) need(indices instanceof Uint32Array && indices.length>0 && indices.length%3===0 && indices.every(v=>v<uv.length/2), 'invalid UV orientation indices');
    // Bit1 negative, bit2 positive, bit4 zero. These are ORIGINAL RENDER
    // indices, never position-welded indices or a guessed dominant UV chart.
    const masks=new Uint8Array(uv.length/2), counts={source_positive:0,source_negative:0,source_degenerate:0,
        output_positive:0,output_negative:0,output_degenerate:0,
        reversed_triangles:0,new_degenerate_triangles:0,ambiguous_triangles:0};
    const signKey=sign=>sign>0 ? 'positive' : sign<0 ? 'negative' : 'degenerate';
    for(let i=0;i<sourceIndices.length;i+=3) {
        const a=sourceIndices[i],b=sourceIndices[i+1],c=sourceIndices[i+2],{sign}=uvSign(uv,a,b,c);
        const mask=sign<0 ? 1 : sign>0 ? 2 : 4;
        masks[a]|=mask; masks[b]|=mask; masks[c]|=mask; counts['source_'+signKey(sign)]++;
    }
    const examples=[],ambiguities=[];
    for(let i=0;i<outputIndices.length;i+=3) {
        const raw=Array.from(outputIndices.subarray(i,i+3)), corners=raw.map(v=>masks[v]);
        const mask=corners[0]|corners[1]|corners[2], known=corners.every(m=>m!==0);
        const expected=known && mask===1 ? -1 : known && mask===2 ? 1 : null;
        const {sign,area}=uvSign(uv,...raw); counts['output_'+signKey(sign)]++;
        const collapse=sign===0 && known && !(mask&4);
        const reversal=sign!==0 && expected!==null && sign!==expected;
        const ambiguous=!collapse && expected===null;
        if(reversal) counts.reversed_triangles++;
        if(collapse) counts.new_degenerate_triangles++;
        if(ambiguous) counts.ambiguous_triangles++;
        const list=(collapse||reversal) ? examples : ambiguous ? ambiguities : null;
        if(list && list.length<256) list.push({row:i/3,source_vertex_triple:raw,
            uv:raw.map(v=>Array.from(uv.subarray(v*2,v*2+2))),corner_source_sign_masks:corners,
            expected_sign:expected,observed_sign:sign,signed_double_area_approx:area,
            finding:collapse ? 'NEW_DEGENERATE' : reversal ? 'REVERSED' : 'AMBIGUOUS_SOURCE_INCIDENCE'});
    }
    const defects=counts.reversed_triangles+counts.new_degenerate_triangles;
    const report={schema:'af-meshoptimizer-js-uv-orientation/1',status:defects ? 'REFUSED' : counts.ambiguous_triangles ? 'UNVERIFIED_AMBIGUOUS' : 'NO_NEW_UV_ORIENTATION_DEFECT_DETECTED',
        acceptance_gate:false,context,counts,examples,ambiguous_examples:ambiguities,
        truncated:defects>examples.length,ambiguous_truncated:counts.ambiguous_triangles>ambiguities.length,
        source_rule:'RETAINED_RENDER_VERTEX_INCIDENT_SIGNS_NEGATIVE_1_POSITIVE_2_ZERO_4',
        what_this_does_not_measure:'UV chart containment/coverage, stretch, tangent frames, sampled texture fidelity or visual approval.'};
    if(defects) { const error=new Error('UV orientation refused: '+JSON.stringify(counts)); error.diagnostic=report; throw error; }
    return report;
}

function renderEdgeIncidences(indices, vertexCount) {
    need(indices instanceof Uint32Array && indices.length>0 && indices.length%3===0 &&
         indices.every(v=>v<vertexCount), 'invalid UV boundary indices');
    const edges=new Map();
    for(let i=0;i<indices.length;i+=3) for(const [a,b] of [[indices[i],indices[i+1]],[indices[i+1],indices[i+2]],[indices[i+2],indices[i]]]) {
        const key=a<b ? `${a},${b}` : `${b},${a}`;
        const prior=edges.get(key);
        if(prior) prior.count++;
        else edges.set(key,{count:1,edge:[a,b],row:i/3});
    }
    return edges;
}

function deriveUVBoundaries(indices, positions) {
    need(positions instanceof Float32Array && positions.length>0 && positions.length%3===0 &&
         positions.every(Number.isFinite), 'finite float32 UV boundary positions required');
    const all=renderEdgeIncidences(indices,positions.length/3);
    const edges=Array.from(all.entries()).filter(([,row])=>row.count===1);
    edges.sort(([a],[b])=>{const x=a.split(',').map(Number),y=b.split(',').map(Number); return x[0]-y[0] || x[1]-y[1];});
    const vertices=new Set(),positionKeys=new Set();
    const keyAt=v=>`${positions[v*3]},${positions[v*3+1]},${positions[v*3+2]}`;
    for(const [,row] of edges) for(const v of row.edge) {vertices.add(v);positionKeys.add(keyAt(v));}
    let renderLocks=0;
    for(let v=0;v<positions.length/3;v++) if(positionKeys.has(keyAt(v))) renderLocks++;
    return {edges,positionKeys,vertexCount:positions.length/3,counts:{source_boundary_edges:edges.length,
        source_boundary_vertices:vertices.size,boundary_locked_positions:positionKeys.size,
        boundary_locked_render_vertices:renderLocks}};
}

function checkUVBoundaries(source, outputIndices, context='output') {
    const output=renderEdgeIncidences(outputIndices,source.vertexCount);
    const counts={...source.counts,preserved_edges:0,missing_edges:0,reversed_edges:0,nonboundary_edges:0},examples=[];
    for(const [key,row] of source.edges) {
        const other=output.get(key);
        const finding=!other ? 'MISSING' : other.count!==1 ? 'NO_LONGER_BOUNDARY' :
            other.edge[0]!==row.edge[0] ? 'REVERSED' : null;
        counts[finding==='MISSING' ? 'missing_edges' : finding==='NO_LONGER_BOUNDARY' ? 'nonboundary_edges' :
            finding==='REVERSED' ? 'reversed_edges' : 'preserved_edges']++;
        if(finding && examples.length<256) examples.push({source_edge:row.edge,source_face_row:row.row,
            output_incident_faces:other?.count??0,output_first_edge:other?.edge??null,finding});
    }
    const defects=counts.missing_edges+counts.reversed_edges+counts.nonboundary_edges;
    const report={schema:'af-meshoptimizer-js-uv-boundaries/1',enabled:true,status:defects ? 'REFUSED' : 'PRESERVED',
        acceptance_gate:false,context,counts,examples,truncated:defects>examples.length,
        source_rule:'SINGLE_INCIDENCE_RENDER_INDEX_EDGE_RETAINED_WITH_DIRECTION',
        what_this_does_not_measure:'UV chart interiors, stretch, triangle overlap, texture fidelity or visual approval.'};
    if(defects) {const error=new Error('UV boundary preservation refused: '+JSON.stringify(counts));error.diagnostic=report;throw error;}
    return report;
}

export function validateUVBoundaries(sourceIndices, outputIndices, positions, context='output') {
    return checkUVBoundaries(deriveUVBoundaries(sourceIndices,positions),outputIndices,context);
}

const disabledUVBoundaries=()=>({schema:'af-meshoptimizer-js-uv-boundaries/1',enabled:false,status:'DISABLED',acceptance_gate:false});

export function experimentalSeamFlags(mask, indices, positions, frozenPositions, sourceSHA) {
    const dimensions=['base_color_linear_abs','metallic_abs','roughness_abs','normal_degrees'];
    const unverified=['mip_filtering','tangent_space_normal_map','unsampled_surface'];
    need(mask && exactKeys(mask,['schema','source_sha256','acceptance_gate','claim','unverified_dimensions','provenance','excluded_face_ids','edge_samples','counts']), 'invalid seam mask shape');
    need(mask.schema==='af-meshoptimizer-js-experimental-seam-mask/1' && mask.source_sha256===sourceSHA && mask.acceptance_gate===false &&
        mask.claim==='FINITE_SAMPLES_ONLY_NOT_VERIFIED_CONTINUITY' && JSON.stringify(mask.unverified_dimensions)===JSON.stringify(unverified),'seam mask source/claim mismatch');
    const provenance=mask.provenance;
    need(provenance && exactKeys(provenance,['measurement_sha256','sampler_sha256','fractions','tolerances']) &&
        [provenance.measurement_sha256,provenance.sampler_sha256].every(v=>typeof v==='string' && /^[0-9a-f]{64}$/.test(v)), 'invalid seam provenance');
    const fractions=provenance.fractions,tolerances=provenance.tolerances;
    need(Array.isArray(fractions) && fractions.length>=3 && fractions.length<=256 && fractions[0]===0 && fractions.at(-1)===1 &&
        fractions.every((v,i)=>typeof v==='number' && Number.isFinite(v) && v>=0 && v<=1 && (!i || v>fractions[i-1])), 'invalid seam sampling fractions');
    const measures=v=>v && exactKeys(v,dimensions) && dimensions.every(k=>typeof v[k]==='number' && Number.isFinite(v[k]) && v[k]>=0 && v[k]<=(k==='normal_degrees'?180:1));
    need(measures(tolerances),'invalid seam comparison tolerances');
    const excluded=mask.excluded_face_ids;
    need(Array.isArray(excluded) && excluded.every((v,i)=>integer(v) && v<indices.length/3 && (!i || v>excluded[i-1])),'invalid excluded faces');
    const boundaries=deriveUVBoundaries(indices,positions),groups=new Map();
    const keyAt=v=>`${positions[v*3]},${positions[v*3+1]},${positions[v*3+2]}`;
    const edgeOrder=(a,b)=>a[0]-b[0] || a[1]-b[1];
    for(const [,row] of boundaries.edges) {
        const endpoints=row.edge.map(keyAt).sort(),key=JSON.stringify(endpoints);
        if(!groups.has(key)) groups.set(key,{endpoints,rows:[]});
        groups.get(key).rows.push({edge:[...row.edge].sort((a,b)=>a-b),face:row.row});
    }
    const pairs=new Map();
    for(const [key,group] of groups) if(group.rows.length===2) {
        group.rows.sort((a,b)=>edgeOrder(a.edge,b.edge));
        pairs.set(JSON.stringify(group.rows.map(r=>r.edge)),{key,faces:group.rows.map(r=>r.face)});
    }
    const supplied=mask.edge_samples;
    need(Array.isArray(supplied) && supplied.length<=pairs.size,'invalid seam sample count');
    const declared={edge_samples:supplied.length,measured:0,sampled_match:0,observed_difference:0,unverified:0,excluded_faces:excluded.length};
    const matched=new Set(),observed=new Set(),seen=new Set();
    for(const row of supplied) {
        need(row && exactKeys(row,['render_edges','source_faces','status','max_deltas']),'invalid seam edge row');
        const edges=row.render_edges;
        need(Array.isArray(edges) && edges.length===2 && edges.every(e=>Array.isArray(e) && e.length===2 && e.every(v=>integer(v) && v<positions.length/3) && e[0]<e[1]) && edgeOrder(edges[0],edges[1])<0,'invalid seam render edges');
        const pair=JSON.stringify(edges),found=pairs.get(pair);
        need(found && !seen.has(pair),'unknown/duplicate seam edge pair');
        need(JSON.stringify(row.source_faces)===JSON.stringify(found.faces),'seam source face/domain mismatch');
        seen.add(pair);
        if(row.status==='MEASURED') {
            need(measures(row.max_deltas),'invalid seam measured deltas');declared.measured++;
            const good=dimensions.every(k=>row.max_deltas[k]<=tolerances[k]);
            declared[good?'sampled_match':'observed_difference']++;
            (good?matched:observed).add(found.key);
        } else {
            need(row.status==='UNVERIFIED' && row.max_deltas===null,'invalid unverified seam row');declared.unverified++;
        }
    }
    need(mask.counts && exactKeys(mask.counts,Object.keys(declared)) && Object.entries(declared).every(([k,v])=>mask.counts[k]===v),'seam counts disagree');
    const used=[...new Set(indices)],positionRows=new Map();
    for(const v of used) {const k=keyAt(v);positionRows.set(k,(positionRows.get(k)??0)+1);}
    const seamPositions=new Set([...positionRows].filter(([,n])=>n>1).map(([k])=>k)),bad=new Set(),candidate=new Set();
    for(const [key,g] of groups) for(const p of g.endpoints) {
        seamPositions.add(p);(matched.has(key)?candidate:bad).add(p);
    }
    const excludedPositions=new Set();
    for(const f of excluded) for(let k=0;k<3;k++) excludedPositions.add(keyAt(indices[f*3+k]));
    for(const p of [...bad,...excludedPositions]) candidate.delete(p);
    const protect=new Set([...seamPositions].filter(p=>!candidate.has(p)));
    for(const p of excludedPositions) protect.add(p);
    const flags=new Uint8Array(positions.length/3);
    for(let v=0;v<flags.length;v++) flags[v]=frozenPositions.has(keyAt(v))?1:protect.has(keyAt(v))?2:0;
    const counts={source_boundary_edges:boundaries.edges.length,source_seam_pairs:pairs.size,
        sampled_match_pairs:matched.size,observed_difference_pairs:observed.size,
        missing_or_unverified_pairs:pairs.size-matched.size-observed.size,
        ambiguous_boundary_groups:[...groups.values()].filter(g=>g.rows.length!==2).length,
        candidate_positions:[...candidate].filter(p=>!frozenPositions.has(p)).length,
        candidate_used_render_vertices:used.filter(v=>candidate.has(keyAt(v)) && flags[v]===0).length,
        protected_used_render_vertices:used.filter(v=>flags[v]===2).length,
        fully_locked_used_render_vertices:used.filter(v=>flags[v]===1).length};
    return {flags,report:{schema:'af-meshoptimizer-js-experimental-seams/1',acceptance_gate:false,
        production_seam_permission:false,claim:mask.claim,unverified_dimensions:unverified,
        provenance,declared_counts:declared,counts,native_flags:{lock:1,protect:2,candidate_unprotected:0},
        native_flags_sha256:hash(flags)}};
}

function validateScene(doc, bin) {
    need(doc.asset?.version === '2.0' && doc.buffers?.length === 1 && !doc.buffers[0].uri && integer(doc.buffers[0].byteLength, 1) && doc.buffers[0].byteLength <= bin.length, 'self-contained single-buffer GLB required');
    need(doc.nodes?.length === 1 && doc.nodes[0].mesh === 0 && doc.meshes?.length === 1 && doc.meshes[0].primitives?.length === 1, 'one raw mesh primitive and owner required');
    need(!doc.nodes[0].skin && !('skin' in doc.nodes[0]) && !(doc.skins?.length) && !(doc.animations?.length) && !doc.meshes[0].weights, 'skins/animations/morph weights unsupported');
    need(doc.scenes?.length === 1 && JSON.stringify(doc.scenes[0].nodes) === '[0]' && (doc.scene ?? 0) === 0 && !(doc.nodes[0].children?.length), 'single raw scene required');
    function noExtensions(value) {
        if (!value || typeof value !== 'object') return;
        for (const [key, child] of Object.entries(value)) {
            need(!(['extensions','extensionsUsed','extensionsRequired'].includes(key) && Object.keys(child ?? {}).length), 'extensions unsupported');
            noExtensions(child);
        }
    }
    noExtensions(doc);
    for (const img of doc.images ?? []) need(!img.uri && integer(img.bufferView) && img.bufferView < doc.bufferViews.length, 'external image unsupported');
    const prim = doc.meshes[0].primitives[0];
    need((prim.mode ?? 4) === 4 && !prim.targets && exactKeys(prim.attributes, ['POSITION','NORMAL','TEXCOORD_0']), 'only triangle POSITION NORMAL TEXCOORD_0 supported');
    const positions = readAccessor(doc, bin, prim.attributes.POSITION, 3, [5126]);
    const normals = readAccessor(doc, bin, prim.attributes.NORMAL, 3, [5126]);
    const uv = readAccessor(doc, bin, prim.attributes.TEXCOORD_0, 2, [5126]);
    need(normals.length === positions.length && uv.length / 2 === positions.length / 3, 'attribute count mismatch');
    const indices = readAccessor(doc, bin, prim.indices, 1, [5121,5123,5125]);
    validateIndices(indices, positions, 'input');
    const topology=validateGeometricTopology(indices,positions,'input');
    return {prim, positions, normals, uv, indices, topology};
}

function encode(doc, bin) {
    const json = Buffer.from(JSON.stringify(doc)), jpad = Buffer.alloc((4-json.length%4)%4, 32);
    const header = Buffer.alloc(12), jhead = Buffer.alloc(8), bhead = Buffer.alloc(8);
    header.writeUInt32LE(0x46546c67,0); header.writeUInt32LE(2,4); header.writeUInt32LE(28+json.length+jpad.length+bin.length,8);
    jhead.writeUInt32LE(json.length+jpad.length,0); jhead.writeUInt32LE(0x4e4f534a,4);
    bhead.writeUInt32LE(bin.length,0); bhead.writeUInt32LE(0x004e4942,4);
    return Buffer.concat([header,jhead,json,jpad,bhead,bin]);
}

export function validateLockedVertices(sourceIndices,outputIndices,locks) {
    // A coincident lock can be interior to another chart. Its continued use is
    // a separate invariant from frozen faces, boundaries and the lock census.
    const used=[...new Set(sourceIndices)].filter(v=>locks[v]).sort((a,b)=>a-b);
    const outputUsed=new Set(outputIndices),missing=used.filter(v=>!outputUsed.has(v));
    const report={schema:'af-meshoptimizer-js-lock-retention/1',
        status:missing.length?'REFUSED':'PRESERVED',acceptance_gate:false,
        source_used_locked_vertices:used.length,retained_locked_vertices:used.length-missing.length,
        missing_count:missing.length,missing_render_ids:missing.slice(0,256),truncated:missing.length>256};
    if(missing.length) {
        const error=new Error('output dropped source-used locked render vertices');
        error.diagnostic=report;throw error;
    }
    return report;
}

// Components use ORIGINAL render-index connectivity, never proximity in UV or XYZ.
function sourceCharts(indices, vertexCount) {
    const parent=Uint32Array.from({length:vertexCount},(_,i)=>i);
    const find=v=>{while(parent[v]!==v){parent[v]=parent[parent[v]];v=parent[v];}return v;};
    for(let i=0;i<indices.length;i+=3) for(let k=1;k<3;k++) {
        const a=find(indices[i]),b=find(indices[i+k]);
        if(a!==b) parent[Math.max(a,b)]=Math.min(a,b);
    }
    const groups=new Map();
    for(let f=0;f<indices.length/3;f++) {
        const root=find(indices[f*3]);
        if(!groups.has(root)) groups.set(root,[]);
        groups.get(root).push(f);
    }
    return [...groups.values()].sort((a,b)=>a[0]-b[0]).map(faces=>({faces,
        vertices:[...new Set(faces.flatMap(f=>Array.from(indices.subarray(f*3,f*3+3))))].sort((a,b)=>a-b)}));
}

function chartTargets(counts,budget) {
    // One face per nonempty complement; remaining budget apportioned by its
    // remaining face capacity. Largest fractional remainder, chart ID breaks ties.
    const targets=counts.map(n=>n ? 1 : 0), capacity=counts.map(n=>Math.max(0,n-1));
    const total=capacity.reduce((a,b)=>a+b,0);
    let left=Math.max(0,budget-targets.reduce((a,b)=>a+b,0));
    if(!total) return targets;
    const remainders=[];
    for(let i=0;i<counts.length;i++) {
        const numerator=BigInt(left)*BigInt(capacity[i]), q=Number(numerator/BigInt(total));
        targets[i]+=q; remainders.push({i,r:numerator%BigInt(total)});
    }
    left=budget-targets.reduce((a,b)=>a+b,0);
    remainders.sort((a,b)=>a.r===b.r ? a.i-b.i : a.r>b.r ? -1 : 1);
    for(const {i} of remainders) if(left>0 && targets[i]<counts[i]) {targets[i]++;left--;}
    return targets;
}

function hashIndices(values) {
    const bytes=Buffer.alloc(values.length*4);
    for(let i=0;i<values.length;i++) bytes.writeUInt32LE(values[i],i*4);
    return hash(bytes);
}

export function restoreUVChartTopology(source,proposal,positions,frozenIds) {
    // No optimizer call here. Restore complete source components, never faces.
    validateGeometricTopology(source,positions,'restoration-source');
    need(proposal instanceof Uint32Array && proposal.length>0 && proposal.length%3===0 &&
        proposal.every(v=>v<positions.length/3),'invalid chart proposal indices');
    need(Array.isArray(frozenIds) && frozenIds.every((f,i)=>integer(f) && f<source.length/3 &&
        (!i || f>frozenIds[i-1])),'invalid restoration frozen IDs');
    const frozenSet=new Set(frozenIds),charts=sourceCharts(source,positions.length/3);
    const owner=new Int32Array(positions.length/3).fill(-1);
    charts.forEach((c,i)=>c.vertices.forEach(v=>owner[v]=i));
    const prefix=Uint32Array.from(frozenIds.flatMap(f=>Array.from(source.subarray(f*3,f*3+3))));
    need(prefix.every((v,i)=>proposal[i]===v),'restoration frozen prefix changed');
    const pieces=charts.map(()=>[]);
    let previous=-1;
    for(let i=prefix.length;i<proposal.length;i+=3) {
        const id=owner[proposal[i]];
        need(id>=previous && id>=0 && owner[proposal[i+1]]===id && owner[proposal[i+2]]===id,'proposal crosses/orders charts');
        pieces[id].push(proposal[i],proposal[i+1],proposal[i+2]);previous=id;
    }
    const original=charts.map(c=>Uint32Array.from(c.faces.filter(f=>!frozenSet.has(f)).flatMap(f=>Array.from(source.subarray(f*3,f*3+3)))));
    let current=pieces.map((a,i)=>{need(a.length<=original[i].length && Boolean(a.length)===Boolean(original[i].length),'proposal exceeds/omits chart source');return Uint32Array.from(a);});
    const equal=(a,b)=>a.length===b.length && a.every((v,i)=>v===b[i]);
    const joined=()=>{
        const a=new Uint32Array(prefix.length+current.reduce((n,c)=>n+c.length,0));
        a.set(prefix);let offset=prefix.length;for(const c of current){a.set(c,offset);offset+=c.length;}return a;
    };
    let indices=joined(),finalTopology;const restored=new Set(),passes=[];
    while(true) {
        const affected=new Set();
        try {finalTopology=validateGeometricTopology(indices,positions,'restoration-output',affected);break;}
        catch(error) {
            if(!error.diagnostic || !affected.size) throw error;
            const implicated=[...new Set([...affected].map(row=>owner[indices[row*3]]))].sort((a,b)=>a-b);
            const newly=implicated.filter(id=>!equal(current[id],original[id]));
            need(newly.length>0 && passes.length<charts.length,'topology restoration made no monotone progress');
            const before=indices.length/3;
            for(const id of newly){need(!restored.has(id),'repeated chart restoration');restored.add(id);current[id]=original[id];}
            indices=joined();
            const counts=error.diagnostic.counts;
            passes.push({pass:passes.length+1,before_triangles:before,after_triangles:indices.length/3,counts,
                reason_types:[...(counts.duplicate_face_pairs?['DUPLICATE_GEOMETRIC_FACE']:[]),
                    ...(counts.overused_edges?['OVERUSED_GEOMETRIC_EDGE']:[]),...(counts.degenerate_faces?['DEGENERATE_GEOMETRIC_FACE']:[])],
                implicated_chart_ids:implicated,newly_restored_chart_ids:newly});
        }
    }
    return {indices,report:{schema:'af-meshoptimizer-js-chart-topology-restoration/1',enabled:true,
        status:restored.size?'RESTORED':'UNCHANGED',acceptance_gate:false,
        source_chart_count:charts.length,proposal_triangles:proposal.length/3,proposal_indices_sha256:hashIndices(proposal),
        restored_chart_ids:[...restored].sort((a,b)=>a-b),restored_chart_count:restored.size,
        pass_count:passes.length,passes,final_topology:finalTopology}};
}

function simplifyUVCharts(scene,protection,settings,locks,simplifier) {
    const frozenSet=new Set(protection.face_ids), charts=sourceCharts(scene.indices,locks.length);
    const minimum=[Infinity,Infinity,Infinity],maximum=[-Infinity,-Infinity,-Infinity];
    for(let v=0;v<locks.length;v++) for(let k=0;k<3;k++) {
        minimum[k]=Math.min(minimum[k],scene.positions[v*3+k]);
        maximum[k]=Math.max(maximum[k],scene.positions[v*3+k]);
    }
    const span=Math.max(...maximum.map((v,k)=>v-minimum[k]));
    need(Number.isFinite(span) && span>0,'invalid source position normalization');
    for(const chart of charts) chart.complement=chart.faces.filter(f=>!frozenSet.has(f));
    const targets=chartTargets(charts.map(c=>c.complement.length),settings.target_triangles-protection.face_ids.length);
    const outputs=[],rows=[];
    for(let id=0;id<charts.length;id++) {
        const chart=charts[id],vertices=chart.vertices,localOf=new Map(vertices.map((v,i)=>[v,i]));
        const uvKeys=new Set(vertices.map(v=>`${scene.uv[v*2]},${scene.uv[v*2+1]}`));
        const reason=!chart.complement.length ? 'ALL_FACES_FROZEN' :
            uvKeys.size!==vertices.length ? 'DUPLICATE_UV_IDENTITIES' : null;
        let output=Uint32Array.from(chart.complement.flatMap(f=>Array.from(scene.indices.subarray(f*3,f*3+3))));
        let scale=null,error=null;
        if(reason===null) {
            const uvPositions=new Float32Array(vertices.length*3),attributes=new Float32Array(vertices.length*6);
            const localLocks=Uint8Array.from(vertices,v=>locks[v]);
            for(let v=0;v<vertices.length;v++) {
                const original=vertices[v];
                uvPositions[v*3]=scene.uv[original*2];uvPositions[v*3+1]=scene.uv[original*2+1];
                for(let k=0;k<3;k++) {
                    attributes[v*6+k]=(scene.positions[original*3+k]-minimum[k])/span;
                    attributes[v*6+3+k]=scene.normals[original*3+k];
                }
            }
            const localInput=Uint32Array.from(output,v=>localOf.get(v));
            scale=simplifier.getScale(uvPositions,3);
            need(Number.isFinite(scale) && scale>0,'invalid chart UV scale');
            let localOutput;
            [localOutput,error]=simplifier.simplifyWithAttributes(localInput,uvPositions,3,attributes,6,
                [settings.position_weight,settings.position_weight,settings.position_weight,
                 settings.normal_weight,settings.normal_weight,settings.normal_weight],localLocks,
                targets[id]*3,settings.target_error,['LockBorder']);
            need(localOutput instanceof Uint32Array && localOutput.length%3===0 &&
                localOutput.length>0 && localOutput.length<=localInput.length &&
                localOutput.every(v=>v<vertices.length) && Number.isFinite(error) && error>=0,'invalid chart library result');
            output=Uint32Array.from(localOutput,v=>vertices[v]);
        }
        const frozenCount=chart.faces.length-chart.complement.length;
        const locked=vertices.filter(v=>locks[v]);
        rows.push({chart_id:id,source_face_ids_sha256:hashIndices(chart.faces),
            source_vertex_ids_sha256:hashIndices(vertices),
            source_indices_sha256:hashIndices(chart.faces.flatMap(f=>Array.from(scene.indices.subarray(f*3,f*3+3)))),
            input_triangles:chart.faces.length,input_vertices:vertices.length,frozen_triangles:frozenCount,
            complement_triangles:chart.complement.length,target_complement_triangles:targets[id],
            output_complement_triangles:output.length/3,actual_triangles:frozenCount+output.length/3,
            target_shortfall:Math.max(0,output.length/3-targets[id]),
            locked_render_vertices:locked.length,locked_source_vertex_ids_sha256:hashIndices(locked),
            output_indices_sha256:hashIndices(output),retained_reason:reason,
            library_result_error:error,library_scale:scale,stop_reason:'UNKNOWN',
            error_domain:'CHART_UV_RELATIVE_PLUS_WEIGHTED_NORMALIZED_XYZ_NORMAL'});
        outputs.push(output);
    }
    const output=new Uint32Array(outputs.reduce((n,a)=>n+a.length,0));
    let offset=0;for(const row of outputs){output.set(row,offset);offset+=row.length;}
    return {output,rows,outputs,normalization:{offset:minimum,span}};
}

async function main() {
    const keys = ['input','protection','settings','library','package'];
    const required = [...keys.flatMap(k=>[k,k+'-sha256']),'runner-sha256','output','report'];
    const options=[...required,'seam-mask','seam-mask-sha256'];
    const args = {};
    for (let i = 2; i < process.argv.length; i += 2) {
        const key = process.argv[i].replace(/^--/,'');
        need(options.includes(key) && !(key in args) && process.argv[i+1], 'unknown/duplicate/missing argument');
        args[key] = process.argv[i+1];
    }
    const hasSeamMask='seam-mask' in args;
    need(exactKeys(args,hasSeamMask?options:required),'incomplete arguments');
    if(hasSeamMask) keys.push('seam-mask');
    const runner = fs.readFileSync(fileURLToPath(import.meta.url));
    need(hash(runner) === args['runner-sha256'], 'runner hash mismatch');
    const inputs = {};
    for (const key of keys) {
        inputs[key] = fs.readFileSync(args[key]);
        need(hash(inputs[key]) === args[key+'-sha256'], key+' hash mismatch');
    }
    need(hash(inputs.library) === LIBRARY_SHA && hash(inputs.package) === PACKAGE_SHA, 'unsupported upstream library/package hash');
    need(JSON.parse(inputs.package).version === '1.2.0', 'upstream package version mismatch');
    const reserved = new Set([...keys.map(k=>path.resolve(args[k])),fileURLToPath(import.meta.url)]);
    need(!reserved.has(path.resolve(args.output)) && !reserved.has(path.resolve(args.report)) && path.resolve(args.output) !== path.resolve(args.report), 'output aliases input');
    need(!fs.existsSync(args.output) && !fs.existsSync(args.report), 'output already exists');
    const settings = JSON.parse(inputs.settings);
    const experiment=settings.schema==='af-meshoptimizer-js-settings/4';
    const oldSettings=settings.schema==='af-meshoptimizer-js-settings/1';
    const chartSettings=settings.schema==='af-meshoptimizer-js-settings/3' || experiment;
    const settingsKeys=['schema','use_scope','target_triangles','target_error','normal_weight','uv_weight','flags'];
    if(!oldSettings) settingsKeys.push('preserve_uv_boundaries');
    if(chartSettings) settingsKeys.push('solver_domain','position_weight');
    if(experiment) settingsKeys.push('seam_mask_sha256');
    need((oldSettings || chartSettings || settings.schema==='af-meshoptimizer-js-settings/2') && exactKeys(settings,settingsKeys) &&
         settings.use_scope === 'EVALUATION_ONLY' && JSON.stringify(settings.flags) === (experiment?'["LockBorder","Permissive"]':'["LockBorder"]') &&
         (oldSettings || typeof settings.preserve_uv_boundaries==='boolean'), 'unsupported settings/flags');
    const preserveUVBoundaries=!oldSettings && settings.preserve_uv_boundaries;
    const solverDomain=chartSettings ? settings.solver_domain : 'geometry';
    need(['geometry','uv_chart','geometry_seam_experiment'].includes(solverDomain) &&
        (solverDomain==='geometry_seam_experiment')===experiment && hasSeamMask===experiment &&
        (!experiment || (!preserveUVBoundaries && settings.seam_mask_sha256===args['seam-mask-sha256'])) &&
        (solverDomain!=='uv_chart' || preserveUVBoundaries) &&
        (!chartSettings || (typeof settings.position_weight==='number' && Number.isFinite(settings.position_weight) && settings.position_weight>=0 && settings.position_weight<=100)), 'invalid solver settings');
    need(integer(settings.target_triangles,1) && Number.isFinite(settings.target_error) && settings.target_error >= 0 && settings.target_error <= 1 && [settings.normal_weight,settings.uv_weight].every(x=>typeof x === 'number' && Number.isFinite(x) && x >= 0 && x <= 100), 'invalid settings values');
    const {doc, bin} = decode(inputs.input), scene = validateScene(doc, bin);
    const protection = JSON.parse(inputs.protection), faceCount = scene.indices.length / 3;
    need(exactKeys(protection,['schema','source_sha256','face_ids']) && protection.schema === 'af-meshoptimizer-js-protection/1' && protection.source_sha256 === args['input-sha256'], 'protection source/schema mismatch');
    need(Array.isArray(protection.face_ids) && protection.face_ids.every((f,i,a)=>integer(f) && f < faceCount && (i===0 || f>a[i-1])), 'protected face IDs must be sorted unique in-range integers');
    need(settings.target_triangles >= protection.face_ids.length && settings.target_triangles <= faceCount, 'target must include frozen faces and not exceed source');
    const frozen = new Uint32Array(protection.face_ids.length*3), protectedSet = new Set(protection.face_ids);
    const complement = new Uint32Array(scene.indices.length-frozen.length), positionKeys = new Set();
    const keyAt = i => `${scene.positions[i*3]},${scene.positions[i*3+1]},${scene.positions[i*3+2]}`;
    let fi=0, ci=0;
    for (let f=0; f<faceCount; f++) for (let k=0;k<3;k++) {
        const v=scene.indices[f*3+k];
        if (protectedSet.has(f)) { frozen[fi++]=v; positionKeys.add(keyAt(v)); }
        else complement[ci++]=v;
    }
    const sourceBoundaries=preserveUVBoundaries ? deriveUVBoundaries(scene.indices,scene.positions) : null;
    if(sourceBoundaries) for(const key of sourceBoundaries.positionKeys) positionKeys.add(key);
    const locks = new Uint8Array(scene.positions.length/3), attributes = new Float32Array(locks.length*5);
    for (let v=0;v<locks.length;v++) {
        locks[v] = positionKeys.has(keyAt(v)) ? 1 : 0;
        attributes.set(scene.normals.subarray(v*3,v*3+3),v*5);
        attributes.set(scene.uv.subarray(v*2,v*2+2),v*5+3);
    }
    let vertexFlags=locks,seamExperiment=null;
    if(experiment) {
        const derived=experimentalSeamFlags(JSON.parse(inputs['seam-mask']),scene.indices,scene.positions,positionKeys,args['input-sha256']);
        vertexFlags=derived.flags;seamExperiment=derived.report;
        seamExperiment.mask_sha256=args['seam-mask-sha256'];
    }
    // Import the bytes already hashed above. The pinned upstream module has no imports.
    const {MeshoptSimplifier: simplifier} = await import('data:text/javascript;base64,'+inputs.library.toString('base64'));
    need(simplifier.supported, 'WASM unsupported'); await simplifier.ready;
    let scale=null,error=null,simplified=complement,charts=[],chartOutputs=[],positionNormalization=null;
    if(solverDomain==='uv_chart') {
        const result=simplifyUVCharts(scene,protection,settings,locks,simplifier);
        simplified=result.output;charts=result.rows;chartOutputs=result.outputs;positionNormalization=result.normalization;
    } else {
        scale=simplifier.getScale(scene.positions,3);error=0;
        need(Number.isFinite(scale) && scale>0,'invalid library scale');
        if(complement.length) [simplified,error]=simplifier.simplifyWithAttributes(complement,scene.positions,3,attributes,5,[settings.normal_weight,settings.normal_weight,settings.normal_weight,settings.uv_weight,settings.uv_weight],vertexFlags,(settings.target_triangles-protection.face_ids.length)*3,settings.target_error,settings.flags);
        need(simplified instanceof Uint32Array && simplified.length<=complement.length && Number.isFinite(error) && error>=0,'invalid library result');
    }
    let finalIndices = new Uint32Array(frozen.length+simplified.length),topologyRestoration=null;
    finalIndices.set(frozen); finalIndices.set(simplified,frozen.length);
    if(solverDomain==='uv_chart') {
        const restored=restoreUVChartTopology(scene.indices,finalIndices,scene.positions,protection.face_ids);
        finalIndices=restored.indices;topologyRestoration=restored.report;
        const changed=new Set(topologyRestoration.restored_chart_ids);
        let offset=frozen.length;
        for(let id=0;id<charts.length;id++) {
            const row=charts[id],attempted=chartOutputs[id];
            row.attempted_complement_triangles=attempted.length/3;
            row.attempted_indices_sha256=hashIndices(attempted);
            row.attempted_complement_indices=changed.has(id)?Array.from(attempted):null;
            row.library_result_applies_to=row.library_result_error===null?'NO_LIBRARY_CALL':'ATTEMPTED_COMPLEMENT';
            if(changed.has(id)) {
                row.retained_reason='GLOBAL_GEOMETRIC_TOPOLOGY_CONFLICT';
                row.output_complement_triangles=row.complement_triangles;
                row.actual_triangles=row.input_triangles;
                row.target_shortfall=Math.max(0,row.complement_triangles-row.target_complement_triangles);
                row.output_indices_sha256=hashIndices(finalIndices.subarray(offset,offset+row.complement_triangles*3));
            }
            offset+=row.output_complement_triangles*3;
        }
    }
    let outputTopology,uvOrientation,lockRetention,uvBoundaries=disabledUVBoundaries();
    try {
        validateIndices(finalIndices,scene.positions, 'output');
        lockRetention=validateLockedVertices(scene.indices,finalIndices,locks);
        outputTopology=validateGeometricTopology(finalIndices,scene.positions,'output');
        uvOrientation=validateUVOrientation(scene.indices,finalIndices,scene.uv,'output');
        if(sourceBoundaries) uvBoundaries=checkUVBoundaries(sourceBoundaries,finalIndices,'output');
    } catch (error) {
        if (error.diagnostic) Object.assign(error.diagnostic, {
            source_sha256:args['input-sha256'],settings_sha256:args['settings-sha256'],
            protection_sha256:args['protection-sha256'],library_sha256:LIBRARY_SHA,
            runner_sha256:hash(runner),frozen_triangles:protection.face_ids.length,
            proposed_output_triangles:finalIndices.length/3,output_glb_written:false});
        throw error;
    }
    const appended = Buffer.alloc(finalIndices.length*4);
    for(let i=0;i<finalIndices.length;i++) appended.writeUInt32LE(finalIndices[i],i*4);
    const newBin=Buffer.concat([bin,appended]);
    doc.bufferViews.push({buffer:0,byteOffset:bin.length,byteLength:appended.length,target:34963});
    doc.accessors.push({bufferView:doc.bufferViews.length-1,componentType:5125,count:finalIndices.length,type:'SCALAR'});
    scene.prim.indices=doc.accessors.length-1; doc.buffers[0].byteLength=newBin.length;
    const output=encode(doc,newBin), actual=finalIndices.length/3;
    const report={schema:'af-meshoptimizer-js-report/1',use_scope:'EVALUATION_ONLY',acceptance_gate:false,
        source_commit:'9d9890c73011d75920af614485296d1e03e95448',library_version:'1.2.0',
        source_sha256:args['input-sha256'],output_sha256:hash(output),library_sha256:LIBRARY_SHA,package_sha256:PACKAGE_SHA,runner_sha256:hash(runner),
        protection_sha256:args['protection-sha256'],settings_sha256:args['settings-sha256'],settings,
        input_triangles:faceCount,actual_triangles:actual,target_triangles:settings.target_triangles,target_shortfall:Math.max(0,actual-settings.target_triangles),
        frozen_triangles:protection.face_ids.length,locked_render_vertices:locks.reduce((a,b)=>a+b,0),locked_positions:positionKeys.size,
        source_topology:scene.topology,output_topology:outputTopology,uv_orientation:uvOrientation,
        uv_boundary_preservation:uvBoundaries,
        locked_vertex_retention:lockRetention,
        topology_restoration:topologyRestoration,
        experimental_seams:seamExperiment,
        solver_domain:solverDomain,uv_weight_usage:solverDomain==='uv_chart'?'UNUSED':'SCORED',
        position_weight_usage:solverDomain==='uv_chart'?'SCORED':'UNUSED',charts,position_normalization:positionNormalization,
        chart_target_policy:solverDomain==='uv_chart'?'ONE_MINIMUM_THEN_CAPACITY_LARGEST_REMAINDER':null,
        source_surface_postflight:solverDomain==='uv_chart'?'UV_CHART_REQUIRES_SOURCE_SURFACE_POSTFLIGHT':experiment?'EXPERIMENTAL_SEAMS_REQUIRE_APPEARANCE_AND_SOURCE_SURFACE_POSTFLIGHT':null,
        library_result_error:error,library_scale:scale,stop_reason:'UNKNOWN',original_bin_bytes:bin.length,original_bin_sha256:hash(bin),
        what_this_is_not:'Visual approval, production verification, surface/UV fidelity, rigging, promotion or runtime evidence.'};
    fs.writeFileSync(args.output,output,{flag:'wx'});
    fs.writeFileSync(args.report,JSON.stringify(report,null,2)+'\n',{flag:'wx'});
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
    main().catch(e=>{
        if (e.diagnostic) console.error(JSON.stringify(e.diagnostic));
        console.error('MESHOPT_JS_REFUSED: '+e.message); process.exitCode=1;
    });
}
