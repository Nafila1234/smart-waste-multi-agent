"""Priority-constrained route optimization using Haversine distance and 2-opt."""

import math


class RoutingAgent:
    PRIORITY_ORDER = {
        "CRITICAL": 4,
        "HIGH": 3,
        "MEDIUM": 2,
        "LOW": 1,
    }

    PRIORITY_LEVELS = [
        "CRITICAL",
        "HIGH",
        "MEDIUM",
        "LOW",
    ]

    EARTH_RADIUS_KM = 6371.0
    MAX_ITERATIONS = 100
    EPSILON = 1e-9

    def __init__(self, depot_latitude, depot_longitude):
        self.depot = {
            "latitude": float(depot_latitude),
            "longitude": float(depot_longitude),
        }

    @staticmethod
    def _validate_coordinates(latitude, longitude, label="location"):
        try:
            latitude = float(latitude)
            longitude = float(longitude)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid coordinates for {label}."
            ) from exc

        if not math.isfinite(latitude) or not math.isfinite(longitude):
            raise ValueError(f"Coordinates for {label} must be finite.")

        if not -90.0 <= latitude <= 90.0:
            raise ValueError(
                f"Latitude for {label} must be between -90 and 90."
            )

        if not -180.0 <= longitude <= 180.0:
            raise ValueError(
                f"Longitude for {label} must be between -180 and 180."
            )

        return latitude, longitude

    def calculate_distance(self, lat1, lon1, lat2, lon2):
        """Return Haversine great-circle distance in kilometres."""
        lat1, lon1 = self._validate_coordinates(lat1, lon1, "point 1")
        lat2, lon2 = self._validate_coordinates(lat2, lon2, "point 2")

        lat1, lon1, lat2, lon2 = map(
            math.radians,
            (lat1, lon1, lat2, lon2),
        )

        delta_lat = lat2 - lat1
        delta_lon = lon2 - lon1

        a = (
            math.sin(delta_lat / 2.0) ** 2
            + math.cos(lat1)
            * math.cos(lat2)
            * math.sin(delta_lon / 2.0) ** 2
        )
        # Guard against small floating-point excursions outside [0, 1].
        a = min(1.0, max(0.0, a))

        central_angle = 2.0 * math.atan2(
            math.sqrt(a),
            math.sqrt(1.0 - a),
        )
        return self.EARTH_RADIUS_KM * central_angle

    def get_priority(self, bin_data):
        """Return a valid priority label; default to LOW for unknown values."""
        priority = str(bin_data.get("priority", "LOW")).strip().upper()
        return priority if priority in self.PRIORITY_ORDER else "LOW"

    def generate_initial_route(self, bins_to_collect):
        """Build a priority-ordered Nearest Neighbour route."""
        priority_groups = {}

        for bin_data in bins_to_collect:
            priority = self.get_priority(bin_data)
            priority_groups.setdefault(priority, []).append(bin_data)

        route = []
        current_lat = self.depot["latitude"]
        current_lon = self.depot["longitude"]

        for priority in self.PRIORITY_LEVELS:
            remaining = list(priority_groups.get(priority, []))

            while remaining:
                nearest_bin = min(
                    remaining,
                    key=lambda bin_data: self.calculate_distance(
                        current_lat,
                        current_lon,
                        bin_data["latitude"],
                        bin_data["longitude"],
                    ),
                )

                route.append(nearest_bin)
                current_lat = float(nearest_bin["latitude"])
                current_lon = float(nearest_bin["longitude"])
                remaining.remove(nearest_bin)

        return route

    def calculate_route_distance(self, route):
        """Calculate round-trip distance, including return to the depot."""
        if not route:
            return 0.0

        total_distance = 0.0
        current_lat = self.depot["latitude"]
        current_lon = self.depot["longitude"]

        for bin_data in route:
            latitude = float(bin_data["latitude"])
            longitude = float(bin_data["longitude"])

            total_distance += self.calculate_distance(
                current_lat,
                current_lon,
                latitude,
                longitude,
            )

            current_lat = latitude
            current_lon = longitude

        total_distance += self.calculate_distance(
            current_lat,
            current_lon,
            self.depot["latitude"],
            self.depot["longitude"],
        )

        return total_distance

    def optimize_route(self, route):
        """
        Improve the route with priority-constrained 2-opt.

        Returns the improved route and the number of accepted improvement
        rounds. The iteration count is not the number of candidate routes
        examined.
        """
        route = list(route)

        if len(route) < 2:
            return route, 0

        current_distance = self.calculate_route_distance(route)
        iterations = 0

        while iterations < self.MAX_ITERATIONS:
            best_route = None
            best_distance = current_distance

            for start in range(len(route) - 1):
                start_priority = self.get_priority(route[start])

                for end in range(start + 1, len(route)):
                    end_priority = self.get_priority(route[end])

                    # Keep reversals within a single priority group.
                    if end_priority != start_priority:
                        break

                    candidate = route.copy()
                    candidate[start:end + 1] = reversed(
                        candidate[start:end + 1]
                    )

                    candidate_distance = self.calculate_route_distance(
                        candidate
                    )

                    if candidate_distance < best_distance - self.EPSILON:
                        best_distance = candidate_distance
                        best_route = candidate

            if best_route is None:
                break

            route = best_route
            current_distance = best_distance
            iterations += 1

        return route, iterations

    def plan_route(self, decisions):
        """Create an initial route and report the 2-opt result."""
        decisions = decisions or []

        bins_to_collect = [
            dict(item)
            for item in decisions
            if item.get("collection_required", False)
        ]

        if not bins_to_collect:
            return {
                "route": [],
                "initial_route_bin_ids": [],
                "optimized_route_bin_ids": [],
                "return_distance_km": 0.0,
                "total_distance_km": 0.0,
                "baseline_distance_km": 0.0,
                "distance_saved_km": 0.0,
                "improvement_percent": 0.0,
                "optimization_improved": False,
                "optimization_iterations": 0,
                "message": "No bins require collection.",
            }

        for bin_data in bins_to_collect:
            bin_id = bin_data.get("bin_id", "Unknown")

            if "latitude" not in bin_data or "longitude" not in bin_data:
                raise ValueError(f"Missing coordinates for {bin_id}")

            latitude, longitude = self._validate_coordinates(
                bin_data["latitude"],
                bin_data["longitude"],
                bin_id,
            )
            bin_data["latitude"] = latitude
            bin_data["longitude"] = longitude

        # Baseline route: priority-constrained Nearest Neighbour.
        initial_route = self.generate_initial_route(bins_to_collect)
        baseline_distance = self.calculate_route_distance(initial_route)

        # Improved route: priority-constrained 2-opt.
        optimized_route, iterations = self.optimize_route(initial_route)
        optimized_distance = self.calculate_route_distance(optimized_route)

        route_details = []
        current_lat = self.depot["latitude"]
        current_lon = self.depot["longitude"]

        for bin_data in optimized_route:
            latitude = float(bin_data["latitude"])
            longitude = float(bin_data["longitude"])

            leg_distance = self.calculate_distance(
                current_lat,
                current_lon,
                latitude,
                longitude,
            )

            route_details.append({
                "bin_id": bin_data.get("bin_id", "Unknown"),
                "priority": self.get_priority(bin_data),
                "action": bin_data.get("action", "COLLECT"),
                "latitude": latitude,
                "longitude": longitude,
                "distance_from_previous_km": round(leg_distance, 3),
            })

            current_lat = latitude
            current_lon = longitude

        return_distance = self.calculate_distance(
            current_lat,
            current_lon,
            self.depot["latitude"],
            self.depot["longitude"],
        )

        distance_saved = baseline_distance - optimized_distance
        if abs(distance_saved) <= self.EPSILON:
            distance_saved = 0.0

        improvement_percent = (
            distance_saved / baseline_distance * 100.0
            if baseline_distance > 0.0
            else 0.0
        )
        improved = distance_saved > self.EPSILON

        return {
            "route": route_details,
            "initial_route_bin_ids": [
                item.get("bin_id", "Unknown")
                for item in initial_route
            ],
            "optimized_route_bin_ids": [
                item.get("bin_id", "Unknown")
                for item in optimized_route
            ],
            "return_distance_km": round(return_distance, 3),
            "total_distance_km": round(optimized_distance, 3),
            "baseline_distance_km": round(baseline_distance, 3),
            "distance_saved_km": round(distance_saved, 3),
            "improvement_percent": round(improvement_percent, 2),
            "optimization_improved": improved,
            "optimization_iterations": iterations,
            "message": (
                "Priority-constrained 2-opt improved the initial route."
                if improved
                else "2-opt found no strict improvement to the initial route."
            ),
        }
