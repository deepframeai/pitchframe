import React, { useRef, useEffect, useState, useMemo, useCallback } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

// --- CONSTANTS ---
const FEET_TO_METERS = 0.3048;
const INCH_TO_METERS = 0.0254;
const MOUND_TO_PLATE_FEET = 60.5;
const MOUND_TO_PLATE_METERS = MOUND_TO_PLATE_FEET * FEET_TO_METERS;
const MPH_TO_MPS = 0.44704;
const BALL_RADIUS_METERS = (2.9 * INCH_TO_METERS) / 2;
const BALL_MASS_KG = 0.145;
const GRAVITY_ACCEL = -9.81; // m/s^2
const AIR_DENSITY = 1.225; // kg/m^3
const DRAG_COEFFICIENT = 0.35; // Assumed constant for now
const BALL_CROSS_SECTIONAL_AREA = Math.PI * BALL_RADIUS_METERS * BALL_RADIUS_METERS;
const PITCH_TYPES = ['Fastball', 'Slider', 'Sweeper', 'Changeup', 'Curveball', 'Cutter', 'Sinker', 'Splitter'];
const PITCH_ABBREVIATIONS = {
    'Fastball': 'FB', 'Slider': 'SL', 'Sweeper': 'SW', 'Changeup': 'CH',
    'Curveball': 'CB', 'Cutter': 'CT', 'Sinker': 'SI', 'Splitter': 'SP'
};
const PITCH_COLOR_MAPPING = {
    'Fastball': '#d9534f',
    'Slider': '#ffff33',
    'Sweeper': '#c49b0b',
    'Changeup': '#5cb85c',
    'Curveball': '#1e90ff',
    'Cutter': '#333333',
    'Sinker': '#f78c4a',
    'Splitter': '#20cfcf',
};
const MAX_VISUALIZED_PITCHES = 10;


// --- REBUILT PHYSICS ENGINE ---

/**
 * Simulates the trajectory of a baseball affected only by gravity and drag.
 */
const runPhysicsSimulation = (initialPosition, initialVelocity) => {
    const dt = 0.001; // Simulation time step
    let pos = initialPosition.clone();
    let vel = initialVelocity.clone();
    const trajectoryPoints = [pos.clone()];
    let time = 0;

    while (pos.z < 0) { // Simulate until the ball crosses the front of home plate
        const v_mag = vel.length();
        if (v_mag === 0) break;

        const gravityForce = new THREE.Vector3(0, GRAVITY_ACCEL * BALL_MASS_KG, 0);
        const dragForceMagnitude = 0.5 * AIR_DENSITY * v_mag * v_mag * BALL_CROSS_SECTIONAL_AREA * DRAG_COEFFICIENT;
        const dragForce = vel.clone().normalize().multiplyScalar(-dragForceMagnitude);

        const totalForce = new THREE.Vector3().add(gravityForce).add(dragForce);
        const acceleration = totalForce.divideScalar(BALL_MASS_KG);

        vel.add(acceleration.clone().multiplyScalar(dt));
        pos.add(vel.clone().multiplyScalar(dt));

        trajectoryPoints.push(pos.clone());
        time += dt;

        if (time > 2.0) break;
    }

    // Interpolate to find the exact point where z=0
    if (trajectoryPoints.length > 1) {
        const lastPoint = trajectoryPoints[trajectoryPoints.length - 2];
        const finalPoint = trajectoryPoints[trajectoryPoints.length - 1];
        if (finalPoint.z > 0 && lastPoint.z <= 0) {
            const t = -lastPoint.z / (finalPoint.z - lastPoint.z);
            const plateCrossingPoint = new THREE.Vector3().lerpVectors(lastPoint, finalPoint, t);
            trajectoryPoints[trajectoryPoints.length - 1] = plateCrossingPoint;
            time -= (1 - t) * dt;
        }
    }

    return { points: trajectoryPoints, timeOfFlight: time };
};

/**
 * Calculates the full trajectory and spin efficiency from measured break data.
 */
const calculateTrajectoryFromBreak = (pitch) => {
    if (pitch.source !== '3d') return { points: [] }; // Don't process 2D pitches
    // --- 1. CONVERT INPUTS TO METRIC & VECTORS ---
    const releaseVelocityMPS = pitch.velocity * MPH_TO_MPS;
    const totalSpinRadS = (pitch.spinRate / 60) * 2 * Math.PI;
    const releasePointMeters = new THREE.Vector3(
        pitch.releasePoint.x * FEET_TO_METERS,
        pitch.releasePoint.y * FEET_TO_METERS,
        -MOUND_TO_PLATE_METERS + (pitch.releasePoint.z * FEET_TO_METERS)
    );
    const initialVelocityVec = new THREE.Vector3(0, 0, 1);
    initialVelocityVec.applyAxisAngle(new THREE.Vector3(1, 0, 0), THREE.MathUtils.degToRad(-pitch.releaseAngleV));
    initialVelocityVec.applyAxisAngle(new THREE.Vector3(0, 1, 0), THREE.MathUtils.degToRad(pitch.releaseAngleH));
    initialVelocityVec.setLength(releaseVelocityMPS);

    // --- 2. GET TIME OF FLIGHT FROM A NO-SPIN (GRAVITY + DRAG) SIMULATION ---
    const noSpinSim = runPhysicsSimulation(releasePointMeters, initialVelocityVec);
    const timeOfFlight = noSpinSim.timeOfFlight;
    if (timeOfFlight < 1e-6) return { points: [], computedSpinEfficiency: 0, timeOfFlight: 0, actualSpinAxis: new THREE.Vector3(0,1,0), totalSpinRadS: 0, spinDirection: 1 };

    // --- 3. CALCULATE AVERAGE MAGNUS ACCELERATION FROM MEASURED BREAK ---
    const magnusDisplacement = new THREE.Vector3(
        pitch.HB * INCH_TO_METERS,
        pitch.iVB * INCH_TO_METERS,
        0
    );
    const avgMagnusAcceleration = magnusDisplacement.clone().multiplyScalar(2 / (timeOfFlight * timeOfFlight));

    // --- 4. CALCULATE THEORETICAL MAX MAGNUS ACCELERATION AT RELEASE ---
    const v_mag_initial = initialVelocityVec.length();
    const spinFactor = (BALL_RADIUS_METERS * totalSpinRadS) / v_mag_initial;
    const liftCoefficient = spinFactor > 0 ? 1 / (2.32 + 0.4 / spinFactor) : 0;
    const maxMagnusForceMagnitude = 0.5 * AIR_DENSITY * v_mag_initial * v_mag_initial * BALL_CROSS_SECTIONAL_AREA * liftCoefficient;
    const maxMagnusAccelerationMagnitude = maxMagnusForceMagnitude / BALL_MASS_KG;

    // --- 5. CALCULATE SPIN EFFICIENCY ---
    let spinEfficiency = 0;
    if (maxMagnusAccelerationMagnitude > 1e-9) {
        const avgMagnusAccelerationMagnitude = avgMagnusAcceleration.length();
        spinEfficiency = avgMagnusAccelerationMagnitude / maxMagnusAccelerationMagnitude;
        spinEfficiency = Math.max(0, Math.min(1, spinEfficiency));
    }

    // --- 6. RECONSTRUCT THE FINAL TRAJECTORY ---
    const finalPoints = [];
    const numPoints = noSpinSim.points.length;
    for (let i = 0; i < numPoints; i++) {
        const t_i = timeOfFlight * (i / (numPoints > 1 ? numPoints - 1 : 1));
        const p_no_spin = noSpinSim.points[i];
        const magnusDisp_i = avgMagnusAcceleration.clone().multiplyScalar(0.5 * t_i * t_i);
        const finalPoint = p_no_spin.clone().add(magnusDisp_i);
        finalPoints.push(finalPoint);
    }

    // --- 7. DETERMINE THE TRUE 3D SPIN AXIS (FOR VISUALIZATION) ---
    const forward = initialVelocityVec.clone().normalize();
    const worldUp = new THREE.Vector3(0, 1, 0);

    const pRight = new THREE.Vector3().crossVectors(worldUp, forward).normalize();
    const pUp = new THREE.Vector3().crossVectors(forward, pRight).normalize();

    const phi = THREE.MathUtils.degToRad(pitch.spinAxis);

    const transverseSpinAxis = pRight.clone().multiplyScalar(Math.cos(phi))
        .add(pUp.clone().multiplyScalar(-Math.sin(phi)))
        .normalize();

    const gyroAxis = forward;
    const isArmSideRun = (pitch.hand === 'R' && pitch.HB > 0) || (pitch.hand === 'L' && pitch.HB < 0);
    const gyroTiltDirection = isArmSideRun ? 1.0 : -1.0;

    const actualSpinAxis = new THREE.Vector3()
        .addScaledVector(transverseSpinAxis, spinEfficiency)
        .addScaledVector(gyroAxis.clone().multiplyScalar(gyroTiltDirection), 1 - spinEfficiency)
        .normalize();

    let spinDirection = 1;

    return {
        points: finalPoints,
        timeOfFlight: timeOfFlight,
        computedSpinEfficiency: spinEfficiency,
        spinAxis: pitch.spinAxis,
        actualSpinAxis: actualSpinAxis,
        totalSpinRadS: totalSpinRadS,
        spinDirection: spinDirection,
        color: PITCH_COLOR_MAPPING[pitch.type] || '#ffffff',
    };
};


// --- REACT COMPONENTS ---

const createModernMarker = (color) => {
    const group = new THREE.Group();
    const markerRadius = BALL_RADIUS_METERS * 1.5;
    const c = new THREE.Color(color);

    const fillMesh = new THREE.Mesh(
        new THREE.CircleGeometry(markerRadius, 32),
        new THREE.MeshStandardMaterial({
            color: c, transparent: true, opacity: 0.3,
            roughness: 0.8, side: THREE.DoubleSide, metalness: 0.1,
            depthTest: false
        })
    );

    const borderMesh = new THREE.Mesh(
        new THREE.RingGeometry(markerRadius * 0.9, markerRadius, 32),
        new THREE.MeshBasicMaterial({ color: c, side: THREE.DoubleSide, depthTest: false })
    );

    borderMesh.position.z = 0.0001;
    group.add(fillMesh, borderMesh);
    return group;
};


const ThreeScene = ({ visualizedPitches, animationProps, setCameraApi, maxTimeOfFlight, hoveredPitch }) => {
    const mountRef = useRef(null);
    const sceneRef = useRef(new THREE.Scene());
    const cameraRef = useRef(new THREE.PerspectiveCamera());
    const controlsRef = useRef(null);
    const pitchObjectsRef = useRef(new Map());

    const trajectories = useMemo(() => {
        const results = new Map();
        visualizedPitches.forEach(pitch => {
            if (pitch.source === '3d') {
                results.set(pitch.id, calculateTrajectoryFromBreak(pitch));
            }
        });
        return results;
    }, [visualizedPitches]);

    useEffect(() => {
        const mount = mountRef.current;
        const scene = sceneRef.current;
        const camera = cameraRef.current;
        scene.scale.x = -1;

        const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
        renderer.setPixelRatio(window.devicePixelRatio);
        renderer.shadowMap.enabled = true;
        mount.appendChild(renderer.domElement);

        camera.fov = 30;
        camera.near = 0.1;
        camera.far = 1000;
        camera.position.set(-1, 0.8, 5);

        const controls = new OrbitControls(camera, renderer.domElement);
        controls.enableDamping = true;
        controls.dampingFactor = 0.1;
        controls.target.set(0, 1.5, -MOUND_TO_PLATE_METERS / 2);
        controls.maxPolarAngle = Math.PI / 1.9;
        controlsRef.current = controls;

        scene.add(new THREE.AmbientLight(0xffffff, 0.8));
        const dirLight = new THREE.DirectionalLight(0xffffff, 1.0);
        dirLight.position.set(20, 30, 50); dirLight.castShadow = true; scene.add(dirLight);
        const ground = new THREE.Mesh(new THREE.PlaneGeometry(400, 400), new THREE.MeshStandardMaterial({ color: 0x3c5b3c, side: THREE.DoubleSide }));
        ground.rotation.x = -Math.PI / 2; ground.position.y = -0.01; ground.receiveShadow = true; scene.add(ground);
        const grid = new THREE.GridHelper(400, 400, 0x9ccc65, 0x9ccc65);
        grid.material.opacity = 0.2; grid.material.transparent = true; scene.add(grid);
        const moundHeight = 10 * INCH_TO_METERS;
        const mound = new THREE.Mesh(new THREE.CylinderGeometry(5 * FEET_TO_METERS, 9 * FEET_TO_METERS, moundHeight, 64), new THREE.MeshStandardMaterial({ color: 0xc2b280 }));
        mound.position.set(0, moundHeight / 2, -MOUND_TO_PLATE_METERS); scene.add(mound);
        const rubber = new THREE.Mesh(new THREE.BoxGeometry(24 * INCH_TO_METERS, 0.05, 6 * INCH_TO_METERS), new THREE.MeshStandardMaterial({ color: 0xfafafa }));
        rubber.position.set(0, moundHeight + 0.01, -MOUND_TO_PLATE_METERS); scene.add(rubber);
        const plateWidth = 17 * INCH_TO_METERS;
        const plateShape = new THREE.Shape();
        plateShape.moveTo(0, 8.5 * INCH_TO_METERS); plateShape.lineTo(-plateWidth / 2, 8.5 * INCH_TO_METERS); plateShape.lineTo(-plateWidth / 2, 0); plateShape.lineTo(0, -8.5 * INCH_TO_METERS); plateShape.lineTo(plateWidth / 2, 0); plateShape.lineTo(plateWidth / 2, 8.5 * INCH_TO_METERS);
        const plate = new THREE.Mesh(new THREE.ShapeGeometry(plateShape), new THREE.MeshStandardMaterial({ color: 0xffffff, side: THREE.DoubleSide }));
        plate.position.set(0, 0.01, (8.5 * INCH_TO_METERS)); plate.rotation.x = -Math.PI / 2; scene.add(plate);
        const szHeight = 2 * FEET_TO_METERS; const szBottom = 1.5 * FEET_TO_METERS; const szDepth = 12 * INCH_TO_METERS;
        const szGroup = new THREE.Group(); szGroup.position.set(0, szBottom + szHeight / 2, szDepth / 2); scene.add(szGroup);
        const szBoxGeo = new THREE.BoxGeometry(plateWidth, szHeight, szDepth);
        szGroup.add(new THREE.Mesh(szBoxGeo, new THREE.MeshStandardMaterial({ color: 0x87cefa, roughness: 0.6, transparent: true, opacity: 0.25, side: THREE.DoubleSide, depthWrite: false, fog: false })));
        szGroup.add(new THREE.LineSegments(new THREE.EdgesGeometry(szBoxGeo), new THREE.LineBasicMaterial({ color: 0xffffff, linewidth: 2, transparent: true, opacity: 0.5 })));

        const animate = () => {
            requestAnimationFrame(animate);
            controls.update();
            renderer.render(scene, camera);
        };
        animate();

        const handleResize = () => {
            if (mount) {
                const w = mount.clientWidth; const h = mount.clientHeight;
                camera.aspect = w / h;
                camera.updateProjectionMatrix();
                renderer.setSize(w, h);
            }
        };
        window.addEventListener('resize', handleResize);
        handleResize();

        setCameraApi({
            setCameraPosition: (pos) => camera.position.set(pos.x, pos.y, pos.z),
            setTarget: (target) => controls.target.set(target.x, target.y, target.z),
        });

        return () => {
            window.removeEventListener('resize', handleResize);
            if (mount && renderer.domElement) mount.removeChild(renderer.domElement);
        };
    }, [setCameraApi]);

    useEffect(() => {
        const scene = sceneRef.current;
        const currentPitchIds = new Set(visualizedPitches.map(p => p.id));

        pitchObjectsRef.current.forEach((obj, id) => {
            if (!currentPitchIds.has(id)) {
                scene.remove(obj.ballGroup, obj.trail, obj.releaseMarker, obj.endPointMarker, obj.trailCap, obj.releaseTrailCap);
                obj.trail.geometry.dispose(); obj.trail.material.dispose();
                obj.seam1.geometry.dispose(); obj.seam1.material.dispose();
                obj.seam2.geometry.dispose(); obj.seam2.material.dispose();
                obj.trailCap.geometry.dispose(); obj.trailCap.material.dispose();
                obj.releaseTrailCap.geometry.dispose(); obj.releaseTrailCap.material.dispose();
                obj.releaseMarker.children.forEach(c => { c.geometry.dispose(); c.material.dispose(); });
                obj.endPointMarker.children.forEach(c => { c.geometry.dispose(); c.material.dispose(); });
                pitchObjectsRef.current.delete(id);
            }
        });

        visualizedPitches.forEach(pitch => {
            if (!pitchObjectsRef.current.has(pitch.id) && trajectories.has(pitch.id)) {
                const trajectory = trajectories.get(pitch.id);
                if (!trajectory || trajectory.points.length === 0) return;

                const pitchColor = trajectory.color;

                const ballGroup = new THREE.Group();
                const ballMesh = new THREE.Mesh(new THREE.SphereGeometry(BALL_RADIUS_METERS, 16, 16), new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.7, metalness: 0.0 }));
                ballMesh.castShadow = true;
                ballGroup.add(ballMesh);

                const seamMaterial = new THREE.LineBasicMaterial({ color: 0xbb0000, linewidth:10 });
                const seamRadius = BALL_RADIUS_METERS * 1.01;
                const seamDetail = 64;
                const seamPoints1 = [], seamPoints2 = [];
                for (let i = 0; i <= seamDetail; i++) {
                    const angle = (i / seamDetail) * Math.PI * 2;
                    seamPoints1.push(new THREE.Vector3(Math.cos(angle) * seamRadius, Math.sin(angle) * seamRadius, 0));
                    seamPoints2.push(new THREE.Vector3(0, Math.cos(angle) * seamRadius, Math.sin(angle) * seamRadius));
                }
                const seamGeo1 = new THREE.BufferGeometry().setFromPoints(seamPoints1);
                const seamGeo2 = new THREE.BufferGeometry().setFromPoints(seamPoints2);
                const seam1 = new THREE.Line(seamGeo1, seamMaterial);
                const seam2 = new THREE.Line(seamGeo2, seamMaterial);
                ballGroup.add(seam1, seam2);

                const axisPin = new THREE.Mesh(new THREE.CylinderGeometry(0.003, 0.003, BALL_RADIUS_METERS * 3, 8), new THREE.MeshBasicMaterial({ color: pitchColor, transparent: true, opacity: 0.7 }));
                axisPin.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 1));
                ballGroup.add(axisPin);

                const initialQuaternion = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), trajectory.actualSpinAxis);

                const curve = new THREE.CatmullRomCurve3(trajectory.points);
                const trailGeo = new THREE.TubeGeometry(curve, 128, BALL_RADIUS_METERS * 0.8, 8, false);
                const trailMat = new THREE.ShaderMaterial({
                    uniforms: { color: { value: new THREE.Color(pitchColor) }, progress: { value: 0.0 } },
                    vertexShader: `varying float vUv; void main() { vUv = uv.x; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
                    fragmentShader: `uniform vec3 color; uniform float progress; varying float vUv; void main() { float opacity = pow(1.0 - abs(vUv - progress), 1.5); if (vUv > progress + 0.001 || progress < 0.001) discard; gl_FragColor = vec4(color, opacity); }`,
                    transparent: true, depthWrite: false,
                });
                const trail = new THREE.Mesh(trailGeo, trailMat);

                const releaseTrailCap = new THREE.Mesh(new THREE.SphereGeometry(BALL_RADIUS_METERS * 0.8, 16, 16), new THREE.MeshBasicMaterial({ color: pitchColor }));
                releaseTrailCap.position.copy(trajectory.points[0]);

                const trailCap = new THREE.Mesh(new THREE.SphereGeometry(BALL_RADIUS_METERS * 0.8, 16, 16), new THREE.MeshBasicMaterial({ color: pitchColor }));
                trailCap.position.copy(trajectory.points.at(-1));
                trailCap.visible = false;

                const releaseMarker = createModernMarker(pitchColor);
                releaseMarker.position.copy(trajectory.points[0]);

                const endPointMarker = createModernMarker(pitchColor);
                const endPointPosition = trajectory.points.at(-1).clone();
                endPointPosition.z = 0.001;
                endPointMarker.position.copy(endPointPosition);
                endPointMarker.visible = false;

                ballGroup.position.copy(trajectory.points[0]);
                ballGroup.visible = false;

                scene.add(ballGroup, trail, releaseMarker, endPointMarker, trailCap, releaseTrailCap);
                pitchObjectsRef.current.set(pitch.id, { ballGroup, trail, releaseMarker, endPointMarker, trailCap, releaseTrailCap, seam1, seam2, trajectory, initialQuaternion });
            }
        });
    }, [visualizedPitches, trajectories]);

    useEffect(() => {
        const { progress, isPlaying } = animationProps;
        const camera = cameraRef.current;

        pitchObjectsRef.current.forEach((obj) => {
            const { ballGroup, trail, releaseMarker, endPointMarker, trailCap, releaseTrailCap, trajectory, initialQuaternion } = obj;
            const { points, timeOfFlight, totalSpinRadS, spinDirection } = trajectory;

            const currentTime = progress * maxTimeOfFlight;
            const pitchProgress = Math.min(currentTime / timeOfFlight, 1.0);

            releaseTrailCap.visible = pitchProgress === 0 && !isPlaying;

            const curve = new THREE.CatmullRomCurve3(points);
            ballGroup.position.copy(curve.getPointAt(pitchProgress));

            const totalRotation = totalSpinRadS * (pitchProgress * timeOfFlight) * spinDirection;
            const rotationThisFrame = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), totalRotation);

            ballGroup.quaternion.copy(initialQuaternion).multiply(rotationThisFrame);

            trail.material.uniforms.progress.value = pitchProgress;

            ballGroup.visible = pitchProgress > 0 && pitchProgress < 1;
            endPointMarker.visible = pitchProgress >= 1;
            trailCap.visible = pitchProgress >= 1;

            if (camera) {
                releaseMarker.quaternion.copy(camera.quaternion);
                endPointMarker.quaternion.copy(camera.quaternion);
            }
        });
    }, [animationProps, maxTimeOfFlight]);

    useEffect(() => {
        // This effect can be used to highlight the hovered pitch in the 3D scene.
        // The functionality was removed as per user request.
        pitchObjectsRef.current.forEach((obj, id) => {
            const isHighlighted = hoveredPitch?.id === id;
            // e.g., obj.trail.material.opacity = isHighlighted ? 1.0 : 0.5;
        });
    }, [hoveredPitch]);

    return <div ref={mountRef} style={{ width: '100%', height: '100%', position: 'absolute', top: 0, left: 0, zIndex: 0 }} />;
};

const PitchLogPanel = ({
                           isOpen,
                           pitchesToDisplay,
                           visualizedPitches,
                           onPitchToggle,
                           onPitchHover,
                           onNewPitch,
                           onDeletePitch,
                           onEditPitch,
                           onSelectAll,
                           onDeselectAll,
                           onDeleteAll,
                           onCsvUpload,
                           onSampleData,
                           filters,
                           onFilterChange,
                           pitcherList,
                           pitchTypeList,
                           hoveredPitch,
                           onClose
                       }) => {
    const fileInputRef = useRef(null);
    const [openFilter, setOpenFilter] = useState(null);

    const handleFileChange = (event) => {
        const file = event.target.files[0];
        if (file) {
            onCsvUpload(file);
        }
        event.target.value = null;
    };

    const handleFilterItemToggle = (filterKey, item) => {
        const currentSelection = filters[filterKey] || [];
        let newSelection;
        if (item === 'all') {
            newSelection = []; // Empty array means 'all' are selected
        } else {
            if (currentSelection.includes(item)) {
                newSelection = currentSelection.filter(i => i !== item);
            } else {
                newSelection = [...currentSelection, item];
            }
        }
        onFilterChange(filterKey, newSelection);
    };

    return (
        <div className={`pitch-log-panel ${isOpen ? 'open' : ''}`}>
            <div className="panel-header">
                <h3>Pitch Log</h3>
                <button className="panel-close-btn" onClick={onClose}>
                    <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>
                </button>
            </div>
            <div className="panel-controls">
                <button onClick={() => onSelectAll(pitchesToDisplay)}>Select All</button>
                <button onClick={onDeselectAll}>Deselect All</button>
                <button onClick={onDeleteAll} className="danger">Delete All</button>
                <button onClick={() => fileInputRef.current?.click()}>Upload CSV</button>
                <input type="file" ref={fileInputRef} onChange={handleFileChange} style={{ display: 'none' }} accept=".csv" />
                <button onClick={onSampleData}>Sample Data</button>
                <button onClick={onNewPitch}>+ New Pitch</button>
            </div>

            <div className="panel-filter-controls">
                <div className="filter-menu-container">
                    <button className="filter-btn" onMouseEnter={() => setOpenFilter('pitcher')} onMouseLeave={() => setOpenFilter(null)}>
                        Filter Pitcher
                        {openFilter === 'pitcher' && (
                            <div className="filter-submenu">
                                <div onClick={() => handleFilterItemToggle('pitcher', 'all')}>All Pitchers</div>
                                {pitcherList.map(pitcher => (
                                    <div key={pitcher} onClick={() => handleFilterItemToggle('pitcher', pitcher)} className={filters.pitcher?.includes(pitcher) ? 'selected' : ''}>
                                        {pitcher}
                                    </div>
                                ))}
                            </div>
                        )}
                    </button>
                </div>
                <div className="filter-menu-container">
                    <button className="filter-btn" onMouseEnter={() => setOpenFilter('type')} onMouseLeave={() => setOpenFilter(null)}>
                        Filter Type
                        {openFilter === 'type' && (
                            <div className="filter-submenu">
                                <div onClick={() => handleFilterItemToggle('type', 'all')}>All Types</div>
                                {pitchTypeList.map(type => (
                                    <div key={type} onClick={() => handleFilterItemToggle('type', type)} className={filters.type?.includes(type) ? 'selected' : ''}>
                                        {type}
                                    </div>
                                ))}
                            </div>
                        )}
                    </button>
                </div>
            </div>

            <div className="pitch-list">
                {pitchesToDisplay.map(pitch => {
                    const isActive = visualizedPitches.some(p => p.id === pitch.id);
                    const isHovered = hoveredPitch?.id === pitch.id;
                    const color = PITCH_COLOR_MAPPING[pitch.type] || '#ffffff';
                    return (
                        <div
                            key={pitch.id}
                            className={`pitch-item ${isActive ? 'active' : ''} ${isHovered ? 'highlighted' : ''}`}
                            onMouseEnter={(e) => onPitchHover(pitch, e)}
                            onMouseLeave={() => onPitchHover(null)}
                        >
                            <div className="pitch-item-main" onClick={() => onPitchToggle(pitch)}>
                                <span className="color-dot" style={{ backgroundColor: color }}></span>
                                <div className="pitch-info">
                                    <span className="pitch-type">{pitch.type}</span>
                                    <span className="pitcher-name">{pitch.pitcher}</span>
                                </div>
                                <span className="pitch-velo">{pitch.source === '3d' ? `${pitch.velocity.toFixed(1)} MPH` : '2D Plot'}</span>
                            </div>
                            {pitch.source === '3d' && (
                                <button className="icon-btn" onClick={() => onEditPitch(pitch)}>
                                    <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M11 4H4a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7"></path><path d="M18.5 2.5a2.121 2.121 0 0 1 3 3L12 15l-4 1 1-4 9.5-9.5z"></path></svg>
                                </button>
                            )}
                            <button className="icon-btn delete-pitch-btn" onClick={() => onDeletePitch(pitch.id)}>
                                <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><polyline points="3 6 5 6 21 6"></polyline><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path><line x1="10" y1="11" x2="10" y2="17"></line><line x1="14" y1="11" x2="14" y2="17"></line></svg>
                            </button>
                        </div>
                    );
                })}
                {pitchesToDisplay.length === 0 && <div className="empty-log-message">No matching pitches.</div>}
            </div>
        </div>
    );
};

const NewPitchForm = ({ isOpen, onClose, onSubmit, editingPitch }) => {
    const getInitialState = () => ({
        pitcher: 'Player', hand: 'R', type: 'Fastball', velocity: '90', spinRate: '2200',
        releaseAngleV: '-2', releaseAngleH: '-2',
        releasePoint: { x: '1', y: '6', z: '6' },
        iVB: '15', HB: '5', spinAxis: '180',
    });

    const [pitch, setPitch] = useState(getInitialState());
    const [formError, setFormError] = useState('');

    useEffect(() => {
        if (isOpen) {
            if (editingPitch) {
                setPitch({
                    ...editingPitch,
                    velocity: String(editingPitch.velocity),
                    spinRate: String(editingPitch.spinRate),
                    releaseAngleV: String(editingPitch.releaseAngleV),
                    releaseAngleH: String(editingPitch.releaseAngleH),
                    iVB: String(editingPitch.iVB),
                    HB: String(editingPitch.HB),
                    spinAxis: String(editingPitch.spinAxis),
                    releasePoint: {
                        x: String(editingPitch.releasePoint.x),
                        y: String(editingPitch.releasePoint.y),
                        z: String(editingPitch.releasePoint.z),
                    }
                });
            } else {
                setPitch(getInitialState());
            }
            setFormError('');
        }
    }, [isOpen, editingPitch]);

    const handleChange = (e) => {
        const { name, value } = e.target;
        setPitch(prev => ({ ...prev, [name]: value }));
    };

    const handleReleasePointChange = (e) => {
        const { name, value } = e.target;
        setPitch(prev => ({ ...prev, releasePoint: { ...prev.releasePoint, [name]: value } }));
    };

    const handleSubmit = (e) => {
        e.preventDefault();

        const numericPitch = {
            ...pitch,
            velocity: parseFloat(pitch.velocity),
            spinRate: parseFloat(pitch.spinRate),
            releaseAngleV: parseFloat(pitch.releaseAngleV),
            releaseAngleH: parseFloat(pitch.releaseAngleH),
            iVB: parseFloat(pitch.iVB),
            HB: parseFloat(pitch.HB),
            spinAxis: parseFloat(pitch.spinAxis),
            releasePoint: {
                x: parseFloat(pitch.releasePoint.x),
                y: parseFloat(pitch.releasePoint.y),
                z: parseFloat(pitch.releasePoint.z),
            }
        };

        const allValues = [
            numericPitch.velocity, numericPitch.spinRate, numericPitch.releaseAngleV,
            numericPitch.releaseAngleH, numericPitch.iVB, numericPitch.HB, numericPitch.spinAxis,
            numericPitch.releasePoint.x, numericPitch.releasePoint.y, numericPitch.releasePoint.z
        ];

        if (allValues.some(v => isNaN(v))) {
            setFormError("Invalid number format in one or more fields.");
            return;
        }

        onSubmit({ ...numericPitch, id: editingPitch ? editingPitch.id : Date.now(), source: '3d' });
        onClose();
    };

    if (!isOpen) return null;

    return (
        <div className="modal-backdrop">
            <div className="modal-content">
                <form onSubmit={handleSubmit}>
                    <h3>{editingPitch ? 'Edit Pitch' : 'Create New Pitch'}</h3>
                    {formError && <p style={{ color: 'var(--danger-color)', textAlign: 'center', margin: '-0.5rem 0 1rem 0' }}>{formError}</p>}
                    <div className="form-grid">
                        <label>Pitcher <input type="text" name="pitcher" value={pitch.pitcher} onChange={handleChange} /></label>
                        <label>Hand
                            <select name="hand" value={pitch.hand} onChange={handleChange}>
                                <option value="R">R</option>
                                <option value="L">L</option>
                            </select>
                        </label>
                        <label>Type
                            <select name="type" value={pitch.type} onChange={handleChange}>
                                {PITCH_TYPES.map(t => <option key={t} value={t}>{t}</option>)}
                            </select>
                        </label>
                        <label>Velocity (mph) <input type="text" name="velocity" value={pitch.velocity} onChange={handleChange} /></label>
                        <label>Spin Rate (rpm) <input type="text" name="spinRate" value={pitch.spinRate} onChange={handleChange} /></label>
                        <label>Spin Axis (deg) <input type="text" name="spinAxis" value={pitch.spinAxis} onChange={handleChange} /></label>
                        <label>Rel. Angle V (deg) <input type="text" name="releaseAngleV" value={pitch.releaseAngleV} onChange={handleChange} /></label>
                        <label>Rel. Angle H (deg) <input type="text" name="releaseAngleH" value={pitch.releaseAngleH} onChange={handleChange} /></label>
                        <label>iVB (in) <input type="text" name="iVB" value={pitch.iVB} onChange={handleChange} /></label>
                        <label>HB (in) <input type="text" name="HB" value={pitch.HB} onChange={handleChange} /></label>
                        <label>Rel. Point X (ft) <input type="text" name="x" value={pitch.releasePoint.x} onChange={handleReleasePointChange} /></label>
                        <label>Rel. Point Y (ft) <input type="text" name="y" value={pitch.releasePoint.y} onChange={handleReleasePointChange} /></label>
                        <label>Rel. Point Z (ft) <input type="text" name="z" value={pitch.releasePoint.z} onChange={handleReleasePointChange} /></label>
                    </div>
                    <div className="form-actions">
                        <button type="button" onClick={onClose}>Cancel</button>
                        <button type="submit">{editingPitch ? 'Save Changes' : 'Add Pitch'}</button>
                    </div>
                </form>
            </div>
        </div>
    );
};


const ConfirmationModal = ({ isOpen, title, message, onConfirm, onCancel, confirmText, cancelText, showAppendReplace = false }) => {
    if (!isOpen) return null;
    return (
        <div className="modal-backdrop">
            <div className="modal-content">
                <h3>{title}</h3>
                <p>{message}</p>
                <div className="form-actions">
                    {showAppendReplace ? (
                        <>
                            <button onClick={() => onConfirm('append')}>Add to Log</button>
                            <button onClick={() => onConfirm('replace')} className="danger">Replace Log</button>
                            <button type="button" onClick={onCancel}>Cancel</button>
                        </>
                    ) : (
                        <>
                            <button type="button" onClick={onCancel}>{cancelText || 'Cancel'}</button>
                            <button onClick={onConfirm} className="danger">{confirmText || 'Confirm'}</button>
                        </>
                    )}
                </div>
            </div>
        </div>
    );
};

const ErrorModal = ({ message, onClose }) => {
    if (!message) return null;
    return (
        <div className="modal-backdrop">
            <div className="modal-content">
                <h3>Error</h3>
                <p>{message}</p>
                <div className="form-actions" style={{ justifyContent: 'center' }}>
                    <button onClick={onClose}>Close</button>
                </div>
            </div>
        </div>
    );
};


const MetricsTooltip = ({ pitch, position }) => {
    const computedMetrics = useMemo(() => {
        if (!pitch || pitch.source !== '3d') return null;
        const traj = calculateTrajectoryFromBreak(pitch);
        if (!traj || traj.points.length === 0) return null;

        const degToClock = (deg) => {
            const totalMinutes = ((deg / 30) + 6) * 60;
            let hours = Math.floor(totalMinutes / 60) % 12;
            if (hours === 0) hours = 12;
            const minutes = Math.round(totalMinutes % 60);
            return `${hours.toString().padStart(2, '0')}:${minutes.toString().padStart(2, '0')}`;
        }

        return {
            computedSpinEfficiency: (traj.computedSpinEfficiency * 100).toFixed(0) + '%',
            spinAxis: degToClock(pitch.spinAxis),
            inducedVerticalBreak: pitch.iVB.toFixed(1),
            horizontalBreak: pitch.HB.toFixed(1),
        };
    }, [pitch]);

    if (!pitch || !computedMetrics) return null;

    const color = PITCH_COLOR_MAPPING[pitch.type] || '#ffffff';

    return (
        <div className="metrics-tooltip" style={{ top: `${position.y}px`, left: `${position.x}px`, borderTop: `3px solid ${color}` }}>
            <h4>{pitch.type} Metrics</h4>
            <div className="metrics-grid">
                <span>Velo</span><strong>{pitch.velocity.toFixed(1)} mph</strong>
                <span>Spin</span><strong>{pitch.spinRate} rpm</strong>
                <span>iVB</span><strong>{computedMetrics.inducedVerticalBreak} in</strong>
                <span>HB</span><strong>{computedMetrics.horizontalBreak} in</strong>
                <span className="computed">Spin Axis</span><strong className="computed">{computedMetrics.spinAxis}</strong>
                <span className="computed">Effic.</span><strong className="computed">{computedMetrics.computedSpinEfficiency}</strong>
            </div>
        </div>
    );
};

const StrikezoneChart = ({ visualizedPitches, onAddPitch, onDeletePitch, onPitchHover, hoveredPitch }) => {
    const [selectedPitchType, setSelectedPitchType] = useState('Fastball');
    const [selectedPitchId, setSelectedPitchId] = useState(null);

    const SZ_WIDTH_INCHES = 17;
    const SZ_HEIGHT_INCHES = 24; // Approx 1.5ft to 3.5ft
    const SZ_BOTTOM_INCHES = 18; // 1.5ft

    const chartWidth = 400;
    const chartHeight = 500;
    const padding = 50;

    const allChartPitches = useMemo(() => {
        return visualizedPitches.map(pitch => {
            let pixelX, pixelY, isStrike, isClamped = false;

            if (pitch.source === '3d') {
                const traj = calculateTrajectoryFromBreak(pitch);
                if (traj.points.length === 0) return null;
                const finalPoint = traj.points[traj.points.length - 1];
                const x_meters = finalPoint.x;
                const y_meters = finalPoint.y;
                const x_inches = x_meters / INCH_TO_METERS;
                const y_inches = y_meters / INCH_TO_METERS;

                pixelX = (x_inches / (SZ_WIDTH_INCHES / 2)) * ((chartWidth - 2 * padding) / 2) + (chartWidth / 2);
                pixelY = chartHeight - padding - ((y_inches - SZ_BOTTOM_INCHES) / SZ_HEIGHT_INCHES) * (chartHeight - 2 * padding);

                isStrike = (x_inches > -SZ_WIDTH_INCHES / 2 && x_inches < SZ_WIDTH_INCHES / 2) && (y_inches > SZ_BOTTOM_INCHES && y_inches < (SZ_BOTTOM_INCHES + SZ_HEIGHT_INCHES));

                if (pixelX < 0) { pixelX = 0; isClamped = true; }
                if (pixelX > chartWidth) { pixelX = chartWidth; isClamped = true; }
                if (pixelY < 0) { pixelY = 0; isClamped = true; }
                if (pixelY > chartHeight) { pixelY = chartHeight; isClamped = true; }

                return { ...pitch, x: pixelX, y: pixelY, strike: isStrike, isClamped };
            }
            // For 'strikezone' source pitches
            return { ...pitch, isClamped: false };
        }).filter(Boolean);
    }, [visualizedPitches]);

    const handleStrikezoneClick = (event) => {
        if (!selectedPitchType) return;
        const strikezoneRect = event.currentTarget.getBoundingClientRect();
        const x = event.clientX - strikezoneRect.left;
        const y = event.clientY - strikezoneRect.top;
        const isStrike = (x > padding && x < chartWidth - padding) && (y > padding && y < chartHeight - padding);

        const newPitch = {
            id: `sz-${Date.now()}`,
            type: selectedPitchType,
            pitcher: 'N/A',
            x, y, strike: isStrike,
            source: 'strikezone'
        };
        onAddPitch(newPitch);
    };

    const handleDeleteClick = () => {
        if (selectedPitchId) {
            onDeletePitch(selectedPitchId);
            setSelectedPitchId(null);
        }
    };

    const handleClearLocalPitches = () => {
        visualizedPitches.forEach(p => {
            if (p.source === 'strikezone') {
                onDeletePitch(p.id)
            }
        });
        setSelectedPitchId(null);
    }

    const pitchCounts = allChartPitches.reduce((acc, p) => { acc[p.type] = (acc[p.type] || 0) + 1; return acc; }, {});
    const strikeCounts = allChartPitches.reduce((acc, p) => { if (p.strike) { acc[p.type] = (acc[p.type] || 0) + 1; } return acc; }, {});
    const totalPitches = allChartPitches.length;
    const totalStrikes = allChartPitches.filter(p => p.strike).length;
    const totalStrikePercentage = totalPitches > 0 ? Math.round((totalStrikes / totalPitches) * 100) : 0;

    return (
        <div className="strikezone-tool-container">
            <div className="sz-controls-panel sz-top">
                <h3>Select a Pitch</h3>
                <div className="sz-pitch-buttons">
                    {PITCH_TYPES.map(pitchType => (
                        <button key={pitchType} className={`sz-pitch-button ${selectedPitchType === pitchType ? 'selected' : ''}`} style={{ '--pitch-color': PITCH_COLOR_MAPPING[pitchType] }} onClick={() => setSelectedPitchType(pitchType)}>
                            {PITCH_ABBREVIATIONS[pitchType]}
                        </button>
                    ))}
                </div>
            </div>

            <div className="sz-main-content">
                <div className="sz-container" onClick={handleStrikezoneClick} style={{width: chartWidth, height: chartHeight, padding: padding}}>
                    <div className="sz-grid" style={{top: padding, left: padding, right: padding, bottom: padding}}>
                        {[...Array(4)].map((_, i) => <div key={`h-${i}`} className="sz-grid-line sz-horizontal" style={{ top: `${i * 33.33}%` }} />)}
                        {[...Array(4)].map((_, i) => <div key={`v-${i}`} className="sz-grid-line sz-vertical" style={{ left: `${i * 33.33}%` }} />)}
                    </div>

                    {allChartPitches.map(pitch => (
                        <div
                            key={pitch.id}
                            className={`sz-pitch-marker ${selectedPitchId === pitch.id ? 'selected' : ''} ${pitch.source === '3d' ? 'projected' : ''} ${hoveredPitch?.id === pitch.id ? 'highlighted' : ''} ${pitch.isClamped ? 'clamped' : ''}`}
                            style={{ left: `${pitch.x}px`, top: `${pitch.y}px`, '--pitch-color': PITCH_COLOR_MAPPING[pitch.type] }}
                            onClick={(e) => { e.stopPropagation(); setSelectedPitchId(pitch.id === selectedPitchId ? null : pitch.id); }}
                            onMouseEnter={() => onPitchHover(pitch)}
                            onMouseLeave={() => onPitchHover(null)}
                        >
                            {!pitch.isClamped && PITCH_ABBREVIATIONS[pitch.type]}
                        </div>
                    ))}
                </div>
            </div>

            <div className="sz-controls-panel sz-bottom">
                <div className="sz-pitch-counts">
                    <h3>Pitch Count | Strike %</h3>
                    <div className="sz-counts-container">
                        {PITCH_TYPES.map(type => {
                            const count = pitchCounts[type] || 0;
                            const strikes = strikeCounts[type] || 0;
                            const percentage = count > 0 ? Math.round((strikes / count) * 100) : 0;
                            if (count === 0) return null;
                            return (
                                <div key={type} className="sz-pitch-count">
                                    <span className="sz-pitch-label" style={{ '--pitch-color': PITCH_COLOR_MAPPING[type] }}>{PITCH_ABBREVIATIONS[type]}</span>
                                    <span className="sz-count-value">{count} | {percentage}%</span>
                                </div>
                            );
                        })}
                        <div className="sz-pitch-count">
                            <span className="sz-pitch-label" style={{ '--pitch-color': 'var(--text-secondary)' }}>All</span>
                            <span className="sz-count-value">{totalPitches} | {totalStrikePercentage}%</span>
                        </div>
                    </div>
                </div>
                <div className="sz-action-buttons">
                    {selectedPitchId && visualizedPitches.find(p => p.id === selectedPitchId)?.source === 'strikezone' && (
                        <button className="sz-action-button danger" onClick={handleDeleteClick}>Delete Pitch</button>
                    )}
                    <button className="sz-action-button" onClick={handleClearLocalPitches}>Clear Pitches</button>
                </div>
            </div>
        </div>
    );
};


export default function App() {
    const [cameraApi, setCameraApi] = useState(null);
    const [allPitches, setAllPitches] = useState([]);
    const [visualizedPitches, setVisualizedPitches] = useState([]);
    const [hoveredPitch, setHoveredPitch] = useState(null);
    const [tooltipPosition, setTooltipPosition] = useState({ x: 0, y: 0 });
    const [animationProps, setAnimationProps] = useState({ isPlaying: false, progress: 0, speed: 1.0 });
    const [isPanelOpen, setIsPanelOpen] = useState(false);
    const [isFormOpen, setIsFormOpen] = useState(false);
    const [editingPitch, setEditingPitch] = useState(null);
    const [isConfirmOpen, setIsConfirmOpen] = useState(false);
    const [confirmProps, setConfirmProps] = useState({});
    const [errorMessage, setErrorMessage] = useState(null);
    const animationFrameRef = useRef();
    const lastTimeRef = useRef();
    const [currentView, setCurrentView] = useState('3d');

    const [filters, setFilters] = useState({ type: [], pitcher: [] });

    const pitcherList = useMemo(() => [...new Set(allPitches.map(p => p.pitcher))].sort(), [allPitches]);
    const pitchTypeList = useMemo(() => [...new Set(allPitches.map(p => p.type))].sort(), [allPitches]);

    const pitchesForLog = useMemo(() => {
        let basePitches = (currentView === '3d')
            ? allPitches.filter(p => p.source === '3d')
            : allPitches;

        let filtered = [...basePitches];
        if (filters.pitcher.length > 0) {
            filtered = filtered.filter(p => filters.pitcher.includes(p.pitcher));
        }
        if (filters.type.length > 0) {
            filtered = filtered.filter(p => filters.type.includes(p.type));
        }

        filtered.sort((a, b) => (b.velocity || 0) - (a.velocity || 0));
        return filtered;
    }, [allPitches, filters, currentView]);

    const maxTimeOfFlight = useMemo(() => {
        if (visualizedPitches.length === 0) return 0.5;
        const flightTimes = visualizedPitches.map(p => calculateTrajectoryFromBreak(p).timeOfFlight).filter(Boolean);
        return Math.max(...flightTimes, 0.5);
    }, [visualizedPitches]);

    const handlePitchToggle = useCallback((pitch) => {
        setVisualizedPitches(prev => {
            const exists = prev.some(p => p.id === pitch.id);
            if (exists) {
                return prev.filter(p => p.id !== pitch.id);
            } else {
                if (currentView === '3d' && prev.filter(p => p.source === '3d').length >= MAX_VISUALIZED_PITCHES) {
                    setErrorMessage(`You can only visualize up to ${MAX_VISUALIZED_PITCHES} pitches at a time in the 3D view.`);
                    return prev;
                }
                return [...prev, pitch];
            }
        });
    }, [currentView]);

    const handlePitchSubmit = (pitchData) => {
        const isNewPitch = !allPitches.some(p => p.id === pitchData.id);

        setAllPitches(prev => {
            if (isNewPitch) {
                return [...prev, pitchData];
            }
            return prev.map(p => (p.id === pitchData.id ? pitchData : p));
        });

        setVisualizedPitches(prev => {
            const isVisualized = prev.some(p => p.id === pitchData.id);
            if (isVisualized) {
                return prev.map(p => (p.id === pitchData.id ? pitchData : p));
            }
            if (isNewPitch) {
                if (currentView === '3d' && prev.filter(p => p.source === '3d').length >= MAX_VISUALIZED_PITCHES) {
                    setErrorMessage(`Pitch added to log, but visualization is full (max ${MAX_VISUALIZED_PITCHES}).`);
                    return prev;
                }
                return [...prev, pitchData];
            }
            return prev;
        });
    };

    const handleNewPitchClick = () => {
        setEditingPitch(null);
        setIsFormOpen(true);
    };

    const handleEditPitchClick = (pitch) => {
        setEditingPitch(pitch);
        setIsFormOpen(true);
    };

    const handleDeletePitch = useCallback((pitchId) => {
        setAllPitches(prev => prev.filter(p => p.id !== pitchId));
        setVisualizedPitches(prev => prev.filter(p => p.id !== pitchId));
    }, []);

    const handleSelectAll = useCallback((pitchesToSelect) => {
        setVisualizedPitches(prev => {
            const currentIds = new Set(prev.map(p => p.id));
            const newPitches = pitchesToSelect.filter(p => !currentIds.has(p.id));

            if (currentView === '3d') {
                const threeD_PitchesInSelection = newPitches.filter(p => p.source === '3d');
                const current3D_Count = prev.filter(p => p.source === '3d').length;
                if (current3D_Count + threeD_PitchesInSelection.length > MAX_VISUALIZED_PITCHES) {
                    setErrorMessage(`Cannot add all. You can only select ${MAX_VISUALIZED_PITCHES - current3D_Count} more pitches.`);
                    const pitchesToActuallyAdd = threeD_PitchesInSelection.slice(0, MAX_VISUALIZED_PITCHES - current3D_Count);
                    return [...prev, ...pitchesToActuallyAdd];
                }
            }
            return [...prev, ...newPitches];
        });
    }, [currentView]);

    const handleDeselectAll = useCallback(() => setVisualizedPitches([]), []);

    const handleDeleteAll = useCallback(() => {
        setConfirmProps({
            title: "Delete All Pitches",
            message: "Are you sure you want to delete all pitches? This action cannot be undone.",
            onConfirm: () => {
                setAllPitches([]);
                setVisualizedPitches([]);
                setIsConfirmOpen(false);
            },
            onCancel: () => setIsConfirmOpen(false),
            confirmText: "Delete All",
        });
        setIsConfirmOpen(true);
    }, []);

    const processCsvData = (text) => {
        const lines = text.split('\n').filter(line => line.trim() !== '');
        if (lines.length < 2) {
            setErrorMessage("CSV file is empty or has no data rows.");
            return;
        }

        const header = lines[0].split(',').map(h => h.trim().replace(/"/g, ''));
        const pitcherNameIndex = header.findIndex(h => h.toLowerCase() === 'pitcher');

        const requiredHeaders = ['Pitcher', 'PitcherThrows', 'TaggedPitchType', 'RelSpeed', 'SpinRate', 'VertRelAngle', 'HorzRelAngle', 'RelSide', 'RelHeight', 'Extension', 'InducedVertBreak', 'HorzBreak', 'SpinAxis'];
        const headerMap = {};

        const originalHeaderMap = {};
        header.forEach((h, i) => {
            originalHeaderMap[h.toLowerCase()] = i;
        });

        let missingHeader = false;
        requiredHeaders.forEach(reqH => {
            const lowerReqH = reqH.toLowerCase();
            if (originalHeaderMap[lowerReqH] === undefined) {
                setErrorMessage(`CSV is missing required header: ${reqH}`);
                missingHeader = true;
            }
            headerMap[reqH] = originalHeaderMap[lowerReqH];
        });
        if (missingHeader) return;

        const newPitches = lines.slice(1).map((line, index) => {
            const data = line.split(',').map(d => d.trim().replace(/"/g, ''));

            if (pitcherNameIndex !== -1 && data.length > pitcherNameIndex + 1) {
                const fullName = `${data[pitcherNameIndex]} ${data[pitcherNameIndex + 1]}`;
                data.splice(pitcherNameIndex, 2, fullName);
            }

            try {
                const extension = parseFloat(data[headerMap['Extension']]);
                if (isNaN(extension)) throw new Error(`Invalid Extension on row ${index + 2}`);

                return {
                    id: Date.now() + index,
                    source: '3d',
                    pitcher: data[headerMap['Pitcher']],
                    hand: data[headerMap['PitcherThrows']],
                    type: data[headerMap['TaggedPitchType']],
                    velocity: parseFloat(data[headerMap['RelSpeed']]),
                    spinRate: parseFloat(data[headerMap['SpinRate']]),
                    releaseAngleV: parseFloat(data[headerMap['VertRelAngle']]),
                    releaseAngleH: parseFloat(data[headerMap['HorzRelAngle']]),
                    releasePoint: {
                        x: parseFloat(data[headerMap['RelSide']]),
                        y: parseFloat(data[headerMap['RelHeight']]),
                        z: extension,
                    },
                    iVB: parseFloat(data[headerMap['InducedVertBreak']]),
                    HB: parseFloat(data[headerMap['HorzBreak']]),
                    spinAxis: parseFloat(data[headerMap['SpinAxis']]),
                };
            } catch (err) {
                console.error(`Error parsing row ${index + 2}:`, data, err);
                setErrorMessage(`Error parsing row ${index + 2}. Check console for details.`);
                return null;
            }
        }).filter(p => p !== null && !Object.values(p).some(val => val === null || (typeof val === 'number' && isNaN(val))));

        if (newPitches.length > 0) {
            const handleCsvConfirm = (action) => {
                if (action === 'append') {
                    setAllPitches(prev => [...prev, ...newPitches]);
                } else if (action === 'replace') {
                    setAllPitches(newPitches);
                    setVisualizedPitches([]);
                }
                setIsConfirmOpen(false);
            };

            setConfirmProps({
                title: "CSV Upload",
                message: `A CSV file with ${newPitches.length} pitches has been loaded. Would you like to add these to the current log or replace the log entirely?`,
                onConfirm: handleCsvConfirm,
                onCancel: () => setIsConfirmOpen(false),
                showAppendReplace: true,
            });
            setIsConfirmOpen(true);
        }
    };

    const handleCsvUpload = (file) => {
        const reader = new FileReader();
        reader.onload = (e) => processCsvData(e.target.result);
        reader.readAsText(file);
    };

    const handleSampleData = async () => {
        try {
            const response = await fetch('/sample_data.csv');
            if (!response.ok) {
                throw new Error('Sample data file not found');
            }
            const text = await response.text();
            processCsvData(text);
        } catch (error) {
            setErrorMessage("Could not load sample data. Make sure 'sample_data.csv' is in your public folder.");
        }
    };

    const handlePitchHover = useCallback((pitch, e) => {
        setHoveredPitch(pitch);
        if (e) {
            const rect = e.currentTarget.getBoundingClientRect();
            const tooltipHeight = 180;
            const viewportHeight = window.innerHeight;
            const spaceBelow = viewportHeight - rect.bottom;

            let y = rect.top;
            if (spaceBelow < tooltipHeight) {
                y = rect.bottom - tooltipHeight - 10;
            }
            setTooltipPosition({ x: rect.left - 280, y: y });
        } else if (!pitch) {
            setHoveredPitch(null);
        }
    }, []);

    const handleAnimate = () => {
        setAnimationProps(prev => ({ ...prev, isPlaying: !prev.isPlaying, progress: prev.progress >= 1 ? 0 : prev.progress }));
    };

    const handleProgressChange = (e) => {
        setAnimationProps(prev => ({ ...prev, progress: parseFloat(e.target.value), isPlaying: false }));
    };

    const handleSpeedChange = (newSpeed) => {
        setAnimationProps(prev => ({ ...prev, speed: newSpeed }));
    };

    const handleCameraChange = useCallback((view) => {
        if (!cameraApi) return;
        const target = { x: 0, y: 1.5, z: -MOUND_TO_PLATE_METERS / 2 };
        let position;
        switch (view) {
            case 'catcher': position = { x: 0, y: 0.8, z: 5 }; break;
            case 'pitcher': position = { x: 0, y: 1.8, z: -MOUND_TO_PLATE_METERS - 7 }; break;
            case 'side': position = { x: 35, y: 1.5, z: -MOUND_TO_PLATE_METERS / 2 }; break;
            case 'top': position = { x: 0, y: 45, z: -MOUND_TO_PLATE_METERS / 2 }; break;
            default: position = { x: 0, y: 0.8, z: 5 };
        }
        cameraApi.setCameraPosition(position);
        cameraApi.setTarget(target);
    }, [cameraApi]);

    const handleFilterChange = (key, value) => {
        setFilters(prev => ({ ...prev, [key]: value }));
    };

    useEffect(() => {
        const loop = (time) => {
            if (lastTimeRef.current === undefined) lastTimeRef.current = time;
            const deltaTime = (time - lastTimeRef.current) / 1000;

            setAnimationProps(prev => {
                if (!prev.isPlaying || maxTimeOfFlight <= 0) {
                    lastTimeRef.current = undefined;
                    return { ...prev, isPlaying: false };
                }
                const newProgress = prev.progress + (deltaTime / maxTimeOfFlight) * prev.speed;
                if (newProgress >= 1) {
                    return { ...prev, progress: 1, isPlaying: false };
                }
                return { ...prev, progress: newProgress };
            });

            lastTimeRef.current = time;
            animationFrameRef.current = requestAnimationFrame(loop);
        };

        if (animationProps.isPlaying) {
            animationFrameRef.current = requestAnimationFrame(loop);
        } else {
            cancelAnimationFrame(animationFrameRef.current);
            lastTimeRef.current = undefined;
        }

        return () => cancelAnimationFrame(animationFrameRef.current);
    }, [animationProps.isPlaying, animationProps.speed, maxTimeOfFlight]);

    useEffect(() => {
        setAnimationProps(prev => ({ ...prev, isPlaying: false, progress: 0 }));
    }, [visualizedPitches]);

    return (
        <div className="app-container">
            <style>{`
                @import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@400;500;700&display=swap');
                :root {
                    --header-height: 60px;
                    --footer-height: 80px;
                    --bg-color: #0a0f14;
                    --panel-bg: rgba(20, 28, 36, 0.8);
                    --border-color: rgba(255, 255, 255, 0.1);
                    --text-primary: #e1e1e6;
                    --text-secondary: #a8a8b3;
                    --accent-primary: #e1e1e6;
                    --danger-color: #d9534f;
                    --font-family: 'Montserrat', sans-serif;
                }
                * { box-sizing: border-box; }
                html, body, #root, .app-container { width: 100%; height: 100%; margin: 0; padding: 0; overflow: hidden; background-color: var(--bg-color); font-family: var(--font-family); color: var(--text-primary); }
                
                .header { position: absolute; top: 0; left: 0; width: 100%; height: var(--header-height); background: var(--panel-bg); backdrop-filter: blur(10px); border-bottom: 1px solid var(--border-color); display: flex; align-items: center; justify-content: space-between; padding: 0 1rem; z-index: 10; }
                .header-left { display: flex; align-items: center; gap: 1rem; }
                .header-title { font-size: 1.2rem; font-weight: 700; letter-spacing: 1px; }
                .view-switcher { display: flex; gap: 0.5rem; }
                .view-switcher button { background: none; border: 1px solid transparent; color: var(--text-secondary); padding: 0.5rem; border-radius: 6px; cursor: pointer; transition: all 0.2s; font-size: 0.8rem; display: flex; align-items: center; gap: 0.5rem; }
                .view-switcher button:hover { color: var(--text-primary); }
                .view-switcher button.active { color: var(--accent-primary); border-color: var(--accent-primary); background: rgba(255,255,255,0.1); }
                .panel-toggle-btn { background: none; border: 1px solid var(--text-secondary); color: var(--text-secondary); border-radius: 6px; padding: 0.5rem; font-size: 0.9rem; cursor: pointer; display: flex; align-items: center; justify-content: center; transition: all 0.2s; gap: 0.5rem; }
                .panel-toggle-btn:hover { color: var(--text-primary); border-color: var(--text-primary); }

                .pitch-log-panel { position: fixed; top: 0; right: -100%; width: 100%; height: 100%; background: var(--bg-color); transition: right 0.4s ease-in-out; z-index: 20; display: flex; flex-direction: column; }
                .pitch-log-panel.open { right: 0; }
                @media (min-width: 768px) {
                    .pitch-log-panel { position: absolute; top: var(--header-height); right: -360px; width: 360px; height: calc(100% - var(--header-height) - var(--footer-height)); border-left: 1px solid var(--border-color); }
                }
                
                .panel-header { padding: 1rem; display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border-color); }
                .panel-header h3 { margin: 0; }
                .panel-close-btn { background: none; border: none; color: var(--text-secondary); cursor: pointer; padding: 0.5rem; }
                @media (min-width: 768px) { .panel-close-btn { display: none; } }
                
                .panel-controls { display: flex; flex-wrap: wrap; gap: 0.5rem; padding: 1rem; border-bottom: 1px solid var(--border-color); }
                .panel-controls button { flex-grow: 1; background: rgba(255,255,255,0.1); border: 1px solid transparent; color: var(--text-secondary); padding: 0.5rem; border-radius: 6px; cursor: pointer; transition: all 0.2s; font-size: 0.8rem; }
                .panel-controls button:hover { background: rgba(255,255,255,0.2); color: var(--text-primary); }
                .panel-controls button.danger { color: var(--danger-color); }

                .panel-filter-controls { display: flex; gap: 0.5rem; padding: 1rem; border-bottom: 1px solid var(--border-color); }
                .filter-menu-container { position: relative; flex-grow: 1; }
                .filter-btn { width: 100%; background: rgba(255,255,255,0.1); border: 1px solid transparent; color: var(--text-secondary); padding: 0.5rem; border-radius: 6px; cursor: pointer; transition: all 0.2s; }
                .filter-menu-container:hover .filter-btn { background: rgba(255,255,255,0.2); color: var(--text-primary); }
                .filter-submenu { position: absolute; top: 100%; left: 0; width: 100%; background: var(--panel-bg); border: 1px solid var(--border-color); border-radius: 6px; z-index: 100; max-height: 200px; overflow-y: auto; }
                .filter-submenu div { padding: 0.5rem 1rem; cursor: pointer; }
                .filter-submenu div:hover { background: rgba(255,255,255,0.1); }
                .filter-submenu div.selected { background: var(--accent-primary); color: var(--bg-color); }

                .pitch-list { flex-grow: 1; overflow-y: auto; padding: 1rem; display: flex; flex-direction: column; gap: 0.5rem; }
                .pitch-item { display: flex; align-items: center; gap: 0.5rem; padding: 0.25rem 0.75rem; border-radius: 6px; background-color: rgba(255,255,255,0.05); transition: all 0.2s; border: 1px solid transparent; }
                .pitch-item.highlighted { background-color: rgba(255,255,255,0.15); }
                .pitch-item.active { background-color: rgba(225, 225, 230, 0.15); box-shadow: 0 0 15px rgba(225, 225, 230, 0.2); border-color: rgba(225, 225, 230, 0.3); }
                .pitch-item-main { display: grid; grid-template-columns: auto 1fr auto; align-items: center; gap: 1rem; flex-grow: 1; cursor: pointer; padding: 0.5rem 0; width: 100%; }
                .pitch-item .color-dot { width: 12px; height: 12px; border-radius: 50%; flex-shrink: 0; }
                .pitch-info { display: flex; flex-direction: column; }
                .pitch-type { font-weight: 500; }
                .pitcher-name { font-size: 0.8rem; color: var(--text-secondary); display: none; }
                .pitch-item:hover .pitcher-name { display: block; }
                .pitch-item .pitch-velo { white-space: nowrap; font-size: 0.9rem; }
                .icon-btn { background: none; border: none; color: var(--text-secondary); cursor: pointer; padding: 0.5rem; border-radius: 50%; }
                .icon-btn:hover { background-color: rgba(255,255,255,0.1); color: var(--text-primary); }
                .delete-pitch-btn:hover { background-color: rgba(217, 83, 79, 0.2); color: var(--danger-color); }
                .empty-log-message { text-align: center; color: var(--text-secondary); padding: 2rem; }
                
                .metrics-tooltip { position: fixed; width: 260px; background: #1c2530; border: 1px solid var(--border-color); border-radius: 8px; padding: 1rem; z-index: 30; pointer-events: none; backdrop-filter: blur(10px); transition: opacity 0.1s; }
                .metrics-tooltip h4 { margin: 0 0 1rem 0; text-align: center; }
                .metrics-grid { display: grid; grid-template-columns: auto 1fr; gap: 0.5rem 1rem; font-size: 0.9rem; }
                .metrics-grid strong { text-align: right; }
                .metrics-grid .computed { color: var(--accent-primary); font-weight: bold; }

                .controls-panel { position: absolute; bottom: 0; left: 0; width: 100%; background: var(--panel-bg); backdrop-filter: blur(10px); padding: 1rem; display: flex; flex-direction: column; align-items: center; gap: 1rem; z-index: 10; border-top: 1px solid var(--border-color); }
                .controls-row { display: flex; flex-wrap: wrap; justify-content: center; align-items: center; gap: 1rem; width: 100%; }
                .play-controls { display: flex; align-items: center; gap: 1rem; width: 100%; max-width: 400px; }

                .play-button { background: rgba(255,255,255,0.1); border: 1px solid var(--border-color); color: var(--text-primary); width: 48px; height: 48px; border-radius: 50%; cursor: pointer; display: flex; align-items: center; justify-content: center; transition: all 0.2s; flex-shrink: 0; }
                .play-button:hover { border-color: var(--accent-primary); transform: scale(1.05); }
                .play-button svg { width: 24px; height: 24px; }
                .play-button .pause-icon { stroke-width: 3; }
                .play-button .play-icon { }

                .timeline-scrubber { flex-grow: 1; -webkit-appearance: none; appearance: none; height: 20px; background: transparent; outline: none; }
                .timeline-scrubber::-webkit-slider-runnable-track { height: 4px; background: rgba(255,255,255,0.2); border-radius: 2px; }
                .timeline-scrubber::-webkit-slider-thumb { -webkit-appearance: none; appearance: none; width: 10px; height: 20px; background: var(--accent-primary); border-radius: 3px; cursor: pointer; margin-top: -8px; box-shadow: 0 0 5px rgba(255,255,0.5); }
                
                .speed-controls, .camera-controls { display: flex; gap: 0.5rem; align-items: center; }
                .speed-controls button, .camera-controls button { background: rgba(255,255,255,0.1); border: 1px solid transparent; color: var(--text-secondary); padding: 0.5rem 1rem; border-radius: 6px; cursor: pointer; transition: all 0.2s; }
                .speed-controls button:hover, .camera-controls button:hover { background: rgba(255,255,255,0.2); color: var(--text-primary); }
                .speed-controls button.active, .camera-controls button.active { background: var(--accent-primary); color: #0a0f14; font-weight: bold; }

                .modal-backdrop { position: fixed; top: 0; left: 0; width: 100%; height: 100%; background: rgba(0,0,0,0.7); backdrop-filter: blur(5px); display: flex; justify-content: center; align-items: center; z-index: 1000; }
                .modal-content { background: var(--bg-color); padding: 2rem; border-radius: 12px; border: 1px solid var(--border-color); width: 90%; max-width: 600px; max-height: 90vh; display: flex; flex-direction: column; }
                .modal-content h3 { margin-top: 0; text-align: center; }
                .modal-content form { display: flex; flex-direction: column; height: 100%; }

.form-grid { 
  display: grid; 
  grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); 
  gap: 1rem; 
  margin-bottom: 1.5rem; 
  overflow-y: auto; 
  flex-grow: 1; 
  padding-right: 1rem; 
  min-height: 0; /* <-- Add this line */
}                .form-grid label { display: flex; flex-direction: column; gap: 0.5rem; font-size: 0.9rem; }
                .form-grid input, .form-grid select { background: rgba(255,255,255,0.1); border: 1px solid var(--border-color); color: var(--text-primary); padding: 0.5rem; border-radius: 6px; }
                .form-actions { display: flex; justify-content: flex-end; gap: 1rem; flex-shrink: 0; padding-top: 1.5rem; border-top: 1px solid var(--border-color); }
                .form-actions button { background: rgba(255,255,255,0.1); border: 1px solid var(--border-color); color: var(--text-primary); padding: 0.75rem 1.5rem; border-radius: 6px; cursor: pointer; transition: all 0.2s; }
                .form-actions button[type="submit"] { background: var(--accent-primary); color: var(--bg-color); font-weight: bold; }
                .form-actions button.danger { background-color: var(--danger-color); }

                .strikezone-tool-container { display: flex; flex-direction: column; align-items: center; justify-content: center; width: 100%; height: 100%; padding: var(--header-height) 0 var(--footer-height) 0; gap: 1rem; }
                .sz-controls-panel { background: var(--panel-bg); backdrop-filter: blur(10px); border: 1px solid var(--border-color); border-radius: 12px; padding: 1rem; width: 90%; max-width: 700px; }
                .sz-controls-panel h3 { margin: 0 0 1rem 0; text-align: center; font-size: 1rem; color: var(--text-secondary); }
                .sz-pitch-buttons { display: flex; justify-content: center; gap: 0.5rem; flex-wrap: wrap; }
                .sz-pitch-button { font-family: var(--font-family); width: 40px; height: 40px; border-radius: 50%; border: 2px solid var(--pitch-color); background: transparent; color: var(--text-primary); cursor: pointer; transition: all 0.2s; }
                .sz-pitch-button:hover { transform: scale(1.05); background-color: var(--pitch-color); color: var(--bg-color); }
                .sz-pitch-button.selected { transform: scale(1.1); background-color: var(--pitch-color); color: var(--bg-color); }
                .sz-main-content { display: flex; justify-content: center; align-items: center; }
                .sz-container { position: relative; background: rgba(0,0,0,0.2); border: 1px solid var(--border-color); cursor: crosshair; width: 90vw; height: calc(90vw * 1.25); max-width: 400px; max-height: 500px; }
                .sz-grid { position: absolute; }
                .sz-grid-line { position: absolute; background-color: rgba(255,255,255,0.2); }
                .sz-grid-line.sz-horizontal { width: 100%; height: 1px; }
                .sz-grid-line.sz-vertical { height: 100%; width: 1px; }
                .sz-pitch-marker { position: absolute; width: 30px; height: 30px; border-radius: 50%; display: flex; align-items: center; justify-content: center; border: 2px solid var(--pitch-color); font-weight: bold; color: var(--text-primary); cursor: pointer; z-index: 10; transform: translate(-50%, -50%); transition: all 0.2s; background: var(--bg-color); }
                .sz-pitch-marker.projected { opacity: 0.6; }
                .sz-pitch-marker.highlighted { box-shadow: 0 0 15px var(--pitch-color); transform: translate(-50%, -50%) scale(1.2); }
                .sz-pitch-marker.selected { box-shadow: 0 0 10px var(--pitch-color); z-index: 20; }
                .sz-pitch-marker.clamped { width: 10px; height: 10px; border-width: 1px; }
                .sz-pitch-counts { text-align: center; }
                .sz-counts-container { display: flex; flex-wrap: wrap; gap: 1rem; justify-content: center; margin-top: 1rem; }
                .sz-pitch-count { display: flex; flex-direction: column; align-items: center; min-width: 60px; }
                .sz-pitch-label { display: flex; align-items: center; justify-content: center; font-weight: bold; border: 2px solid var(--pitch-color); width: 40px; height: 40px; border-radius: 50%; color: var(--text-primary); }
                .sz-count-value { font-size: 0.8rem; margin-top: 0.5rem; }
                .sz-action-buttons { display: flex; justify-content: center; gap: 1rem; margin-top: 1.5rem; }
                .sz-action-button { background: rgba(255,255,255,0.1); border: 1px solid transparent; color: var(--text-secondary); padding: 0.5rem 1rem; border-radius: 6px; cursor: pointer; transition: all 0.2s; }
                .sz-action-button:hover { background: rgba(255,255,255,0.2); color: var(--text-primary); }
                .sz-action-button.danger { color: var(--danger-color); }
                .sz-action-button.danger:hover { background: rgba(217, 83, 79, 0.2); }

                /* --- EDITS FOR MOBILE RESPONSIVENESS --- */

                /* Hide icon SVGs on desktop and show text */
                .view-switcher button svg, .panel-toggle-btn svg {
                    display: none;
                }
                .view-switcher button span, .panel-toggle-btn span {
                    display: inline;
                }

                /* Mobile Header & Controls */
                @media (max-width: 768px) {
                    .header {
                        flex-wrap: wrap;
                        gap: 0.5rem;
                        height: auto;
                        padding: 0.5rem 1rem;
                    }
                    .header-left {
                        flex-grow: 1;
                    }

                    /* 1. Make header buttons into icons on mobile */
                    .view-switcher button span, .panel-toggle-btn span {
                        display: none; /* Hide text */
                    }
                    .view-switcher button svg, .panel-toggle-btn svg {
                        display: block; /* Show icon */
                        margin: 0 auto;
                    }
                    .view-switcher button, .panel-toggle-btn {
                        padding: 0.5rem;
                        width: 40px;
                        height: 40px;
                        flex-shrink: 0;
                    }
                    .view-switcher {
                        gap: 0.5rem;
                    }
                    .header-title {
                        font-size: 1.1rem;
                    }

                    /* 2. Make 3D controls slimmer on mobile */
                    .controls-panel {
                        padding: 0.5rem;
                        gap: 0.5rem;
                        flex-direction: column;
                    }
                    .controls-row {
                        gap: 0.75rem;
                    }
                    .play-controls {
                        gap: 0.75rem;
                    }
                    .play-button {
                        width: 40px;
                        height: 40px;
                    }
                    .play-button svg {
                        width: 20px;
                        height: 20px;
                    }
                    .speed-controls button, .camera-controls button {
                        padding: 0.25rem 0.75rem;
                        font-size: 0.75rem;
                    }
                    .speed-controls, .camera-controls {
                        gap: 0.25rem;
                    }
                    
                    /* 3. Make New Pitch Form mobile friendly */
                    .modal-content {
                        width: 95%;
                        padding: 1.5rem;
                    }
                    .form-grid {
                        grid-template-columns: 1fr;
                        padding-right: 0.5rem;
                    }
                    .form-actions {
                        flex-direction: column;
                    }
                    .form-actions button {
                        width: 100%;
                    }
                }
                
                

                /* Desktop Controls Layout */
                @media (min-width: 768px) {
                    .controls-panel {
                        flex-direction: row;
                        padding: 1rem 2rem;
                        justify-content: space-between;
                        align-items: center;
                    }
                    .controls-row {
                        justify-content: center;
                        width: auto;
                    }
                    .play-controls {
                        max-width: none;
                        flex-grow: 1;
                    }
                }
            `}</style>

            <div className="header">
                <div className="header-left">
                    <div className="header-title">PitchFrame</div>
                    <div className="view-switcher">
                        <button onClick={() => setCurrentView('3d')} className={currentView === '3d' ? 'active' : ''} title="3D Pitch Shape">
                            <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"></path><polyline points="3.27 6.96 12 12.01 20.73 6.96"></polyline><line x1="12" y1="22.08" x2="12" y2="12"></line></svg>
                            <span>3D Pitch Flight</span>
                        </button>
                        <button onClick={() => setCurrentView('strikezone')} className={currentView === 'strikezone' ? 'active' : ''} title="Strikezone">
                            <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><rect x="3" y="3" width="18" height="18" rx="2" ry="2"></rect><line x1="3" y1="9" x2="21" y2="9"></line><line x1="3" y1="15" x2="21" y2="15"></line><line x1="9" y1="3" x2="9" y2="21"></line><line x1="15" y1="3" x2="15" y2="21"></line></svg>
                            <span>2D Strikezone</span>
                        </button>
                    </div>
                </div>
                <button className="panel-toggle-btn" onClick={() => setIsPanelOpen(!isPanelOpen)} title={isPanelOpen ? 'Hide Log' : 'Show Log'}>
                    <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><line x1="8" y1="6" x2="21" y2="6"></line><line x1="8" y1="12" x2="21" y2="12"></line><line x1="8" y1="18" x2="21" y2="18"></line><line x1="3" y1="6" x2="3.01" y2="6"></line><line x1="3" y1="12" x2="3.01" y2="12"></line><line x1="3" y1="18" x2="3.01" y2="18"></line></svg>
                    <span>{isPanelOpen ? 'Hide Log' : 'Show Log'}</span>
                </button>
            </div>

            <PitchLogPanel
                isOpen={isPanelOpen}
                onClose={() => setIsPanelOpen(false)}
                pitchesToDisplay={pitchesForLog}
                visualizedPitches={visualizedPitches}
                onPitchToggle={handlePitchToggle}
                onPitchHover={handlePitchHover}
                onNewPitch={handleNewPitchClick}
                onEditPitch={handleEditPitchClick}
                onDeletePitch={handleDeletePitch}
                onSelectAll={handleSelectAll}
                onDeselectAll={handleDeselectAll}
                onDeleteAll={handleDeleteAll}
                onCsvUpload={handleCsvUpload}
                onSampleData={handleSampleData}
                filters={filters}
                onFilterChange={handleFilterChange}
                pitcherList={pitcherList}
                pitchTypeList={pitchTypeList}
                hoveredPitch={hoveredPitch}
            />

            <NewPitchForm
                isOpen={isFormOpen}
                onClose={() => setIsFormOpen(false)}
                onSubmit={handlePitchSubmit}
                editingPitch={editingPitch}
            />

            <ConfirmationModal
                isOpen={isConfirmOpen}
                {...confirmProps}
            />

            <ErrorModal message={errorMessage} onClose={() => setErrorMessage(null)} />

            <MetricsTooltip pitch={hoveredPitch} position={tooltipPosition} />

            {currentView === '3d' && (
                <>
                    <div className="controls-panel">
                        <div className="controls-row play-controls">
                            <button className="play-button" onClick={handleAnimate} disabled={visualizedPitches.length === 0}>
                                {animationProps.isPlaying ? (
                                    <svg className="pause-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round"><path d="M6 4h4v16H6zM14 4h4v16h-4z"></path></svg>
                                ) : (
                                    <svg className="play-icon" viewBox="0 0 24 24" fill="currentColor"><path d="M8 5v14l11-7z"></path></svg>
                                )}
                            </button>
                            <input
                                type="range" className="timeline-scrubber" min="0" max="1" step="0.001"
                                value={animationProps.progress} onChange={handleProgressChange} disabled={visualizedPitches.length === 0}
                            />
                        </div>
                        <div className="controls-row">
                            <div className="speed-controls">
                                {[0.25, 0.5, 1.0].map(speed => (
                                    <button key={speed} onClick={() => handleSpeedChange(speed)} className={animationProps.speed === speed ? 'active' : ''}>{speed}x</button>
                                ))}
                            </div>
                        </div>
                        <div className="controls-row">
                            <div className="camera-controls">
                                <button onClick={() => handleCameraChange('catcher')}>Catcher</button>
                                <button onClick={() => handleCameraChange('pitcher')}>Pitcher</button>
                                <button onClick={() => handleCameraChange('side')}>Side</button>
                                <button onClick={() => handleCameraChange('top')}>Top</button>
                            </div>
                        </div>
                    </div>

                    <ThreeScene
                        visualizedPitches={visualizedPitches.filter(p => p.source === '3d')}
                        animationProps={animationProps}
                        setCameraApi={setCameraApi}
                        maxTimeOfFlight={maxTimeOfFlight}
                        hoveredPitch={hoveredPitch}
                    />
                </>
            )}

            {currentView === 'strikezone' && (
                <StrikezoneChart
                    allPitches={allPitches}
                    visualizedPitches={visualizedPitches}
                    onAddPitch={handlePitchSubmit}
                    onDeletePitch={handleDeletePitch}
                    onPitchHover={handlePitchHover}
                    hoveredPitch={hoveredPitch}
                />
            )}

        </div>
    );
}
