import { useMemo } from "react";
import * as THREE from "three";
import { useLoader, type ThreeElements } from "@react-three/fiber";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";

/**
 * NASA's official GOES-R spacecraft model (public/models/GOES-R.glb, from
 * science.nasa.gov/mission/goes-spacecraft-3d-model). Centred and scaled to
 * fit a unit box so the story camera can frame it.
 */
export const SATELLITE_URL = "/models/GOES-R.glb";

export function Satellite(props: ThreeElements["group"]) {
  const gltf = useLoader(GLTFLoader, SATELLITE_URL);
  const model = useMemo(() => {
    const root = gltf.scene.clone(true);
    const box = new THREE.Box3().setFromObject(root);
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());
    const s = 1 / Math.max(size.x, size.y, size.z);
    root.scale.setScalar(s);
    root.position.copy(center.multiplyScalar(-s));
    root.traverse((o) => {
      const m = (o as THREE.Mesh).material as THREE.MeshStandardMaterial | undefined;
      if (m && "envMapIntensity" in m) m.envMapIntensity = 1.2;
    });
    return root;
  }, [gltf]);
  return (
    <group {...props}>
      <primitive object={model} />
    </group>
  );
}

useLoader.preload(GLTFLoader, SATELLITE_URL);
