#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

class TrackerPID(Node):
    def __init__(self):
        super().__init__('seguidor_node')

        # MEJORA 1: Queue size a 1. Solo leemos el frame MÁS RECIENTE.
        # Esto evita que el robot persiga "fantasmas" del pasado si hay lag.
        self.sub = self.create_subscription(Point, '/vision/ball_position', self.position_callback, 1)
        self.pub = self.create_publisher(JointTrajectory, '/pan_tilt_controller/joint_trajectory', 10)

        # --- Parámetros de sintonización PID ---
        self.kp_pan = 0.0006
        self.kd_pan = 0.0001

        self.kp_tilt = 0.0006
        self.kd_tilt = 0.000

        # Estado anterior
        self.prev_error_pan = 0.0
        self.prev_error_tilt = 0.0
        self.last_time = self.get_clock().now().nanoseconds / 1e9

        # Posición virtual actual (0.0 radianes = Centro)
        self.current_pan_rad = 0.0       
        self.current_tilt_rad = 0.0   

        # MEJORA 2: Variables para el filtro de suavizado
        self.filtered_x = 320.0
        self.filtered_y = 240.0
        self.alpha = 0.4 # Factor de suavizado. (1.0 = sin filtro, 0.1 = muy suave/ignora mucha vibración)

        self.get_logger().info("Controlador PID de seguimiento iniciado. (Centro = 0.0 rad)")

    def position_callback(self, msg):
        if msg.z == 0.0:
            # Pelota no detectada. Mantenemos posición actual.
            return

        # MEJORA 2 (Continuación): Filtro Exponencial (EMA)
        # En vez de creerle al 100% al nuevo (X,Y) que puede venir vibrando,
        # lo promediamos con la posición anterior para "suavizar" el movimiento.
        self.filtered_x = (self.alpha * msg.x) + ((1.0 - self.alpha) * self.filtered_x)
        self.filtered_y = (self.alpha * msg.y) + ((1.0 - self.alpha) * self.filtered_y)

        # 1. Calcular Errores usando las coordenadas suavizadas
        error_pan = 320.0 - self.filtered_x
        error_tilt = 240.0 - self.filtered_y

        # MEJORA 3: Zona muerta mejorada
        # Evita que los servos tiemblen por la diferencia mínima.
        if abs(error_pan) < 18.0:  # Aumenté un poquito el margen de tolerancia a 18 pixeles
            error_pan = 0.0
            self.prev_error_pan = 0.0 # Resetea la memoria para que el derivativo no dé tirones
            
        if abs(error_tilt) < 18.0:
            error_tilt = 0.0
            self.prev_error_tilt = 0.0

        # Si ambos errores son 0 (la pelota está al centro), no tiene caso mandar calcular y mandar nada
        if error_pan == 0.0 and error_tilt == 0.0:
            self.last_time = self.get_clock().now().nanoseconds / 1e9
            return

        # 2. Calcular dt con el reloj de ROS
        current_time = self.get_clock().now().nanoseconds / 1e9
        dt = current_time - self.last_time
        if dt <= 0:
            dt = 0.01

        # Derivada
        d_pan = (error_pan - self.prev_error_pan) / dt
        d_tilt = (error_tilt - self.prev_error_tilt) / dt

        # 3. Calcular Delta de Movimiento
        delta_pan = (self.kp_pan * error_pan) + (self.kd_pan * d_pan)
        delta_tilt = (self.kp_tilt * error_tilt) + (self.kd_tilt * d_tilt)

        # 4. Actualizar Posición
        self.current_pan_rad += delta_pan
        self.current_tilt_rad += delta_tilt

        # 5. Restricción preventiva (-1.57 a 1.57 es un barrido completo de ~180 grados)
        # NOTA: Dejé el límite superior del pan en 0.13 como lo tenías.
        self.current_pan_rad = max(-1.57, min(0.13, self.current_pan_rad))
        self.current_tilt_rad = max(-1.57, min(1.57, self.current_tilt_rad))

        # 6. Guardar estado
        self.prev_error_pan = error_pan
        self.prev_error_tilt = error_tilt
        self.last_time = current_time

        # 7. Armar y enviar trayectoria
        traj_msg = JointTrajectory()
        traj_msg.joint_names = ['pan_joint', 'tilt_joint']

        point = JointTrajectoryPoint()
        point.positions = [self.current_pan_rad, self.current_tilt_rad]
        traj_msg.points.append(point)

        self.pub.publish(traj_msg)

def main(args=None):
    rclpy.init(args=args)
    node = TrackerPID()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()