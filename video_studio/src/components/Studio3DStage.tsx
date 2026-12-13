import React, { useLayoutEffect, useMemo } from "react";
import { ThreeCanvas } from "@remotion/three";
import { useThree } from "@react-three/fiber";
import * as THREE from "three";
import { BODY12_EDGES, THEME } from "../theme";
import { Vec3 } from "../types";

interface Studio3DStageProps {
  width: number;
  height: number;
  gtPts: Vec3[];
  predPts: Vec3[];
  predColor: string;
  azimuthRad: number;
  elevationRad: number;
  distance?: number;
}

const BoneCapsule: React.FC<{
  a: Vec3;
  b: Vec3;
  radius: number;
  color: string;
  opacity?: number;
  emissiveIntensity?: number;
}> = ({ a, b, radius, color, opacity = 1.0, emissiveIntensity = 0.45 }) => {
  const { mid, length, quat } = useMemo(() => {
    const va = new THREE.Vector3(a[0], a[1], a[2]);
    const vb = new THREE.Vector3(b[0], b[1], b[2]);
    const dir = new THREE.Vector3().subVectors(vb, va);
    const len = dir.length();
    const m = new THREE.Vector3().addVectors(va, vb).multiplyScalar(0.5);
    const q = new THREE.Quaternion();
    if (len > 1e-5) {
      q.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.clone().normalize());
    }
    return { mid: m, length: Math.max(len, 0.001), quat: q };
  }, [a, b]);

  return (
    <mesh position={mid} quaternion={quat}>
      <cylinderGeometry args={[radius * 0.92, radius, length, 16]} />
      <meshStandardMaterial
        color={color}
        emissive={color}
        emissiveIntensity={emissiveIntensity}
        roughness={0.28}
        metalness={0.35}
        transparent={opacity < 1}
        opacity={opacity}
      />
    </mesh>
  );
};

const Skeleton3DMesh: React.FC<{
  pts: Vec3[];
  color: string;
  boneRadius: number;
  jointRadius: number;
  opacity?: number;
  emissiveIntensity?: number;
}> = ({ pts, color, boneRadius, jointRadius, opacity = 1.0, emissiveIntensity = 0.5 }) => (
  <group>
    {BODY12_EDGES.map(([i, j, w], idx) => (
      <BoneCapsule
        key={`b-${idx}`}
        a={pts[i]}
        b={pts[j]}
        radius={boneRadius * w}
        color={color}
        opacity={opacity}
        emissiveIntensity={emissiveIntensity}
      />
    ))}
    {pts.map((p, idx) => (
      <mesh key={`j-${idx}`} position={[p[0], p[1], p[2]]}>
        <sphereGeometry args={[jointRadius, 18, 18]} />
        <meshStandardMaterial
          color="#FFFFFF"
          emissive={color}
          emissiveIntensity={emissiveIntensity * 1.35}
          roughness={0.18}
          metalness={0.5}
          transparent={opacity < 1}
          opacity={opacity}
        />
      </mesh>
    ))}
  </group>
);

const CameraRig: React.FC<{
  azim: number;
  elev: number;
  dist: number;
  target: [number, number, number];
}> = ({ azim, elev, dist, target }) => {
  const { camera } = useThree();
  const camX = target[0] + Math.sin(azim) * Math.cos(elev) * dist;
  const camY = target[1] + Math.sin(elev) * dist;
  const camZ = target[2] + Math.cos(azim) * Math.cos(elev) * dist;

  useLayoutEffect(() => {
    camera.position.set(camX, camY, camZ);
    camera.lookAt(target[0], target[1], target[2]);
    if ("fov" in camera) {
      (camera as THREE.PerspectiveCamera).fov = 35;
    }
    camera.updateProjectionMatrix();
  }, [camera, camX, camY, camZ, target]);

  return null;
};

/**
 * Volumetric Three.js 3D Studio Stage (v2 — Auto-Fit Bounding Sphere Framing):
 * Guarantees >= 16% breathing margin around ALL 12 joints in both portrait & landscape
 * viewports (ZERO clipped hands/arms during T-poses, kicks, or overhead raises!).
 */
export const Studio3DStage: React.FC<Studio3DStageProps> = ({
  width,
  height,
  gtPts,
  predPts,
  predColor,
  azimuthRad,
  elevationRad,
  distance,
}) => {
  const { floorY, target, autoDist, pelvisX, pelvisZ } = useMemo(() => {
    const all = [...gtPts, ...predPts];
    let minX = 999, maxX = -999;
    let minY = 999, maxY = -999;
    let minZ = 999, maxZ = -999;
    for (const p of all) {
      if (p[0] < minX) minX = p[0];
      if (p[0] > maxX) maxX = p[0];
      if (p[1] < minY) minY = p[1];
      if (p[1] > maxY) maxY = p[1];
      if (p[2] < minZ) minZ = p[2];
      if (p[2] > maxZ) maxZ = p[2];
    }
    const cx = (minX + maxX) * 0.5;
    const cy = (minY + maxY) * 0.5;
    const cz = (minZ + maxZ) * 0.5;
    // Bounding sphere radius around center
    let maxR = 0.55;
    for (const p of all) {
      const r = Math.hypot(p[0] - cx, p[1] - cy, p[2] - cz);
      if (r > maxR) maxR = r;
    }
    const aspect = width / Math.max(1, height);
    const vFov = (35 * Math.PI) / 180;
    const hFov = 2 * Math.atan(Math.tan(vFov / 2) * aspect);
    const minHalfFov = Math.min(vFov, hFov) * 0.5;
    // 1.34x safety padding guarantees generous studio framing on all 4 edges!
    const fitDist = Math.max(2.9, (maxR / Math.sin(minHalfFov)) * 1.34);

    return {
      floorY: Math.min(-0.66, minY - 0.10),
      target: [cx, cy - 0.04, cz] as [number, number, number],
      autoDist: distance ? Math.max(distance, fitDist) : fitDist,
      pelvisX: (gtPts[6][0] + gtPts[7][0]) * 0.5,
      pelvisZ: (gtPts[6][2] + gtPts[7][2]) * 0.5,
    };
  }, [gtPts, predPts, width, height, distance]);

  return (
    <ThreeCanvas
      width={width}
      height={height}
      style={{ width, height, display: "block" }}
      gl={{ antialias: true, alpha: true }}
    >
      <color attach="background" args={["#060912"]} />
      <fog attach="fog" args={["#060912", 5.2, 10.5]} />

      <CameraRig azim={azimuthRad} elev={elevationRad} dist={autoDist} target={target} />

      <ambientLight intensity={0.58} color="#CBD5E1" />
      <directionalLight position={[2.8, 4.5, 3.2]} intensity={1.85} color="#FFF7ED" />
      <directionalLight position={[-3.2, 2.2, -2.5]} intensity={1.2} color="#38BDF8" />
      <pointLight position={[0, 1.8, 1.6]} intensity={0.95} color={predColor} distance={7} />

      {/* Clean GVHMR-inspired Studio Floor Platform */}
      <group position={[0, floorY, 0]}>
        <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.004, 0]}>
          <circleGeometry args={[1.85, 64]} />
          <meshStandardMaterial color="#0B1120" roughness={0.62} metalness={0.25} />
        </mesh>
        <gridHelper args={[3.2, 16, "#1E293B", "#131C2E"]} position={[0, 0.001, 0]} />
        <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, 0.003, 0]}>
          <ringGeometry args={[0.96, 0.99, 64]} />
          <meshBasicMaterial color={predColor} transparent opacity={0.38} />
        </mesh>
        <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, 0.003, 0]}>
          <ringGeometry args={[1.48, 1.50, 64]} />
          <meshBasicMaterial color="#94A3B8" transparent opacity={0.14} />
        </mesh>
        <mesh rotation={[-Math.PI / 2, 0, 0]} position={[pelvisX, 0.004, pelvisZ]}>
          <circleGeometry args={[0.42, 32]} />
          <meshBasicMaterial color="#020308" transparent opacity={0.55} />
        </mesh>
      </group>

      {/* Translucent Holographic Emerald MoCap GT Skeleton */}
      <Skeleton3DMesh
        pts={gtPts}
        color={THEME.gt}
        boneRadius={0.019}
        jointRadius={0.032}
        opacity={0.58}
        emissiveIntensity={0.45}
      />

      {/* Solid Emissive Model 3D Skeleton */}
      <Skeleton3DMesh
        pts={predPts}
        color={predColor}
        boneRadius={0.024}
        jointRadius={0.038}
        opacity={0.98}
        emissiveIntensity={0.68}
      />
    </ThreeCanvas>
  );
};
