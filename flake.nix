# flake.nix
# Standalone MorphNet package: `nix run github:IceCubeMaker/morphnet`.
# No NixOS config needed; the same derivation is what the NixOS module uses.
{
  description = "MorphNet — evolutionary string-rewriting networks with an interactive TUI";

  inputs.nixpkgs.url = "github:nixos/nixpkgs/nixos-unstable";

  outputs =
    { self, nixpkgs }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "x86_64-darwin"
        "aarch64-darwin"
      ];
      forAllSystems = nixpkgs.lib.genAttrs systems;

      mkMorphnet =
        pkgs:
        pkgs.python3Packages.buildPythonApplication {
          pname = "morphnet";
          version = "0.1.0";
          pyproject = true;

          src = self;

          nativeBuildInputs = [ pkgs.python3Packages.setuptools ];

          # Pure stdlib: the TUI uses curses, which ships with Python.
          propagatedBuildInputs = [ ];

          # Run the full unittest suite during the build.
          doCheck = true;
          checkPhase = ''
            runHook preCheck
            ${pkgs.python3.interpreter} -m unittest discover -s tests
            runHook postCheck
          '';

          meta = {
            description = "Evolutionary string-rewriting networks with interactive TUI";
            mainProgram = "morphnet";
            license = pkgs.lib.licenses.mit;
            platforms = pkgs.lib.platforms.unix;
          };
        };
    in
    {
      packages = forAllSystems (
        system:
        let
          morphnet = mkMorphnet nixpkgs.legacyPackages.${system};
        in
        {
          default = morphnet;
          morphnet = morphnet;
        }
      );

      apps = forAllSystems (system: {
        default = {
          type = "app";
          program = "${self.packages.${system}.default}/bin/morphnet";
        };
      });

      checks = forAllSystems (system: {
        default = self.packages.${system}.default;
      });

      devShells = forAllSystems (system: {
        default = nixpkgs.legacyPackages.${system}.mkShell {
          packages = [ nixpkgs.legacyPackages.${system}.python3 ];
        };
      });

      formatter = forAllSystems (system: nixpkgs.legacyPackages.${system}.nixfmt-rfc-style);
    };
}
