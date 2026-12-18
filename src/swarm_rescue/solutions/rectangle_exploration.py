"""
Algorithme d'exploration de carte par rectangles axis-aligned.
Utilise Dijkstra pour trouver le chemin optimal entre deux zones rectangulaires.
"""

import heapq
import math
from typing import List, Tuple, Optional


class Issue:
    """Représente une intersection (passage) entre deux rectangles."""
    
    def __init__(self, centre: Tuple[float, float], dest: 'Piece'):
        self.centre = centre
        self.dest = dest
    
    def __repr__(self):
        return f"Issue(centre={self.centre}, dest={self.dest.index})"


class Piece:
    """Représente un rectangle (pièce) du graphe."""
    
    def __init__(self, index: int, min_coords: Tuple[float, float], 
                 max_coords: Tuple[float, float]):
        self.index = index
        self.min = min_coords
        self.max = max_coords
        self.centre = ((min_coords[0] + max_coords[0]) / 2.0,
                       (min_coords[1] + max_coords[1]) / 2.0)
        self.issues: List[Issue] = []
        
        # Utilisés par Dijkstra
        self.dist = float('inf')
        self.prev: Optional['Piece'] = None
        self.visited = False
    
    def __repr__(self):
        return f"Piece({self.index}, centre={self.centre})"
    
    def __lt__(self, other):
        """Comparaison pour la min-heap."""
        return self.dist < other.dist


class RectangleGraph:
    """Construit et gère le graphe de rectangles."""
    
    def __init__(self, rectangles: List[Tuple[Tuple[float, float], Tuple[float, float]]]):
        """
        Args:
            rectangles: Liste de tuples ((x_min, y_min), (x_max, y_max))
        """
        self.pieces: List[Piece] = []
        self._construct_graph(rectangles)
    
    def _construct_graph(self, rectangles: List[Tuple[Tuple[float, float], Tuple[float, float]]]):
        """Crée les pièces et détecte les issues."""
        
        # 3a. Créer les pièces
        for i, (min_coords, max_coords) in enumerate(rectangles):
            piece = Piece(i, min_coords, max_coords)
            self.pieces.append(piece)
        
        # 3b. Détecter les issues (intersections)
        for i in range(len(self.pieces)):
            for j in range(i + 1, len(self.pieces)):
                inter = self._intersection(self.pieces[i], self.pieces[j])
                if inter is not None:
                    # Centre de l'intersection
                    c = ((inter[0][0] + inter[1][0]) / 2.0,
                         (inter[0][1] + inter[1][1]) / 2.0)
                    
                    # Créer les Issues
                    issue_ij = Issue(c, self.pieces[j])
                    issue_ji = Issue(c, self.pieces[i])
                    
                    # Ajouter à la liste Python
                    self.pieces[i].issues.append(issue_ij)
                    self.pieces[j].issues.append(issue_ji)
    
    @staticmethod
    def _intersection(a: Piece, b: Piece) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
        """
        Calcule l'intersection entre deux rectangles.
        
        Returns:
            ((x_min, y_min), (x_max, y_max)) ou None si pas d'intersection.
        """
        inter_min_x = max(a.min[0], b.min[0])
        inter_max_x = min(a.max[0], b.max[0])
        inter_min_y = max(a.min[1], b.min[1])
        inter_max_y = min(a.max[1], b.max[1])
        
        if inter_min_x >= inter_max_x or inter_min_y >= inter_max_y:
            return None
        
        return ((inter_min_x, inter_min_y), (inter_max_x, inter_max_y))
    
    def dijkstra(self, source_idx: int, destination_idx: int) -> List[Piece]:
        """
        Exécute l'algorithme Dijkstra pour trouver le chemin le plus court.
        
        Returns:
            Liste de Piece du chemin, du source au destination.
        """
        # Réinitialiser tous les états
        for piece in self.pieces:
            piece.dist = float('inf')
            piece.prev = None
            piece.visited = False
        
        source = self.pieces[source_idx]
        destination = self.pieces[destination_idx]
        source.dist = 0
        
        # Les indices départagent les distances égales sans comparer les pièces.
        heap = [(0.0, source.index, source)]
        
        while heap:
            current_dist, _, u = heapq.heappop(heap)
            
            if u.visited:
                continue
            
            u.visited = True
            
            if u == destination:
                break
            
            # Relaxation sur chaque issue
            for issue in u.issues:
                v = issue.dest
                if v.visited:
                    continue
                
                # Poids = distance u.centre → issue.centre + issue.centre → v.centre
                dist_u_to_issue = math.hypot(u.centre[0] - issue.centre[0],
                                              u.centre[1] - issue.centre[1])
                dist_issue_to_v = math.hypot(issue.centre[0] - v.centre[0],
                                              issue.centre[1] - v.centre[1])
                weight = dist_u_to_issue + dist_issue_to_v
                
                new_dist = u.dist + weight
                if new_dist < v.dist:
                    v.dist = new_dist
                    v.prev = u
                    heapq.heappush(heap, (new_dist, v.index, v))
        
        if not destination.visited:
            return []

        # Reconstruire le chemin
        return self._reconstruct_path(destination)
    
    def _reconstruct_path(self, destination: Piece) -> List[Piece]:
        """Remonte la chaîne des pièces du destination au source."""
        path = []
        current = destination
        while current is not None:
            path.insert(0, current)
            current = current.prev
        return path
    
    def build_waypoints(self, pieces_path: List[Piece]) -> List[Tuple[float, float]]:
        """
        Construit la liste alternée centres/issues à partir du chemin de pièces.
        
        Returns:
            Liste de waypoints (x, y).
        """
        waypoints = []
        
        for i, piece in enumerate(pieces_path):
            # Ajouter le centre de la pièce
            waypoints.append(piece.centre)
            
            # Si ce n'est pas la dernière pièce, ajouter l'issue
            if i < len(pieces_path) - 1:
                next_piece = pieces_path[i + 1]
                issue = self._find_issue(piece, next_piece)
                if issue:
                    waypoints.append(issue.centre)
        
        return waypoints
    
    @staticmethod
    def _find_issue(u: Piece, v: Piece) -> Optional[Issue]:
        """Trouve l'issue entre deux pièces connectées."""
        for issue in u.issues:
            if issue.dest == v:
                return issue
        return None
    
    def find_piece_containing_point(self, point: Tuple[float, float]) -> Optional[int]:
        """
        Trouve l'index de la pièce contenant le point donné.
        
        Returns:
            Index de la pièce ou None.
        """
        x, y = point
        for piece in self.pieces:
            if (piece.min[0] <= x <= piece.max[0] and 
                piece.min[1] <= y <= piece.max[1]):
                return piece.index
        return None


def compute_exploration_path(rectangles: List[Tuple[Tuple[float, float], Tuple[float, float]]],
                              start: Tuple[float, float],
                              end: Tuple[float, float]) -> Optional[List[Tuple[float, float]]]:
    """
    Calcule le chemin d'exploration complet entre deux points.
    
    Args:
        rectangles: Liste de rectangles axis-aligned
        start: Point de départ (x, y)
        end: Point d'arrivée (x, y)
    
    Returns:
        Liste de waypoints ou None si pas de chemin.
    """
    graph = RectangleGraph(rectangles)
    
    # Trouver les pièces source et destination
    source_idx = graph.find_piece_containing_point(start)
    dest_idx = graph.find_piece_containing_point(end)
    
    if source_idx is None or dest_idx is None:
        return None
    
    # Calculer le chemin par Dijkstra
    pieces_path = graph.dijkstra(source_idx, dest_idx)
    
    if not pieces_path:
        return None
    
    # Reconstruire les waypoints
    return graph.build_waypoints(pieces_path)
