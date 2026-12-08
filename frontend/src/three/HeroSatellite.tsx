import { Suspense, useEffect, useMemo, useRef } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { Satellite } from "./Satellite";

function Env() {
  const { gl, scene } = useThree();
  useEffect(() => {
    const pmrem = new THREE.PMREMGenerator(gl);
    const env = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environment = env;
    scene.environmentIntensity = 0.45;
    return () => {
      env.dispose();
      pmrem.dispose();
      scene.environment = null;
    };
  }, [gl, scene]);
  return null;
}

function Rig({ reduced, scroll }: { reduced: boolean; scroll: React.MutableRefObject<number> }) {
  const group = useRef<THREE.Group>(null);
  const { pointer } = useThree();
  const intro = useRef(0);
  useFrame((state, dt) => {
    const g = group.current;
    if (!g) return;
    intro.current = Math.min(1, intro.current + dt * 0.45);
    const e = 1 - Math.pow(1 - intro.current, 3);
    const t = reduced ? 0 : state.clock.elapsedTime;
    const s = scroll.current;
    const targetY = -0.95 + t * 0.08 + s * 1.2 + (reduced ? 0 : pointer.x * 0.25);
    const targetX = 0.35 + (reduced ? 0 : -pointer.y * 0.12) + s * 0.3;
    g.rotation.y += (targetY - g.rotation.y) * Math.min(1, dt * 3);
    g.rotation.x += (targetX - g.rotation.x) * Math.min(1, dt * 3);
    g.rotation.z = 0.25;
    g.position.y = (1 - e) * -0.8 + Math.sin(t * 0.6) * 0.03 + s * 0.4;
    g.position.x = 0.15;
    g.scale.setScalar(0.85 + 0.25 * e);
  });
  return (
    <group ref={group}>
      <Suspense fallback={null}>
        <Satellite />
      </Suspense>
    </group>
  );
}

export default function HeroSatellite({ reduced, scroll }: { reduced: boolean; scroll: React.MutableRefObject<number> }) {
  const dpr = useMemo<[number, number]>(() => [1, 1.75], []);
  return (
    <Canvas dpr={dpr} camera={{ fov: 30, position: [0, 0.1, 2.5] }} gl={{ antialias: true, alpha: true }} aria-hidden>
      <Env />
      <ambientLight intensity={0.18} />
      <directionalLight position={[3, 2, 2.5]} intensity={2.3} color="#fff1e0" />
      <directionalLight position={[-3, -0.5, -2]} intensity={3.2} color="#ff6a2b" />
      <directionalLight position={[0, 3, -3]} intensity={0.8} color="#a7d3e4" />
      <Rig reduced={reduced} scroll={scroll} />
    </Canvas>
  );
}
