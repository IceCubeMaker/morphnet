"""Interactive shell for MorphNet."""
import curses
import sys
from pathlib import Path


def launch_shell() -> int:
    """Launch the interactive shell TUI."""
    try:
        return curses.wrapper(shell_main)
    except curses.error:
        # Not in a terminal, fall back to text menu
        return text_shell()


def text_shell() -> int:
    """Fallback text-based shell for non-interactive environments."""
    while True:
        print("\nMorphNet Shell")
        print("=" * 40)
        print("1. Train on problems")
        print("2. Resume training")
        print("3. Run demo")
        print("4. View champions")
        print("5. Add problems manually")
        print("6. View problems")
        print("7. Remove problems")
        print("8. Exit")
        print()
        
        choice = input("Choose option (1-8): ").strip()
        
        if choice == "8":
            break
        elif choice == "1":
            text_train()
        elif choice == "2":
            text_resume()
        elif choice == "3":
            text_demo()
        elif choice == "4":
            text_champions()
        elif choice == "5":
            text_add_problems()
        elif choice == "6":
            text_view_problems()
        elif choice == "7":
            text_remove_problems()
        else:
            print("Invalid choice")
    
    return 0


def text_train():
    """Text-based training setup."""
    # First, pick a problems file
    problem_files = get_problem_files()
    
    if not problem_files:
        print("\nNo problem files found in current directory.")
        print("Create one with option 5 (Add problems manually)")
        input("Press Enter to continue...")
        return
    
    print("\nAvailable problem files:")
    for i, f in enumerate(problem_files, 1):
        print(f"{i}. {f}")
    
    choice = input("\nSelect file number: ").strip()
    try:
        idx = int(choice) - 1
        if 0 <= idx < len(problem_files):
            problems = problem_files[idx]
        else:
            print("Invalid choice")
            input("Press Enter to continue...")
            return
    except ValueError:
        print("Invalid number")
        input("Press Enter to continue...")
        return
    
    # Show settings with defaults
    settings = {
        "problems": problems,
        "generations": "100",
        "population": "60",
        "speed": "1.0"
    }
    
    while True:
        print("\n" + "=" * 50)
        print("Training Settings")
        print("=" * 50)
        
        keys = list(settings.keys())
        for i, key in enumerate(keys, 1):
            print(f"{i}. {key:15s} = {settings[key]}")
        
        print(f"{len(keys) + 1}. Start training")
        print(f"{len(keys) + 2}. Cancel")
        print("\nEnter number to edit, or select Start to begin:")
        
        choice = input("> ").strip()
        
        try:
            idx = int(choice)
            if idx == len(keys) + 1:
                # Start training
                break
            elif idx == len(keys) + 2:
                # Cancel
                return
            elif 1 <= idx <= len(keys):
                # Edit setting
                key = keys[idx - 1]
                current = settings[key]
                new_val = input(f"New value for {key} [{current}]: ").strip()
                if new_val:
                    settings[key] = new_val
            else:
                print("Invalid choice")
        except ValueError:
            print("Please enter a number")
    
    cmd = ["morphnet", "train", 
           "--problems", settings["problems"],
           "--generations", settings["generations"],
           "--population", settings["population"],
           "--speed", settings["speed"]]
    
    print(f"\nRunning: {' '.join(cmd)}\n")
    import subprocess
    subprocess.run(cmd)
    input("\nPress Enter to continue...")


def text_resume():
    """Text-based resume."""
    runs_dir = Path("runs")
    if not runs_dir.exists():
        print("No runs found in ./runs/")
        input("Press Enter to continue...")
        return
    
    run_dirs = sorted([d for d in runs_dir.iterdir() if d.is_dir()])
    if not run_dirs:
        print("No runs found in ./runs/")
        input("Press Enter to continue...")
        return
    
    print("\nAvailable runs:")
    for i, d in enumerate(run_dirs, 1):
        print(f"{i}. {d.name}")
    
    choice = input("\nSelect run number: ").strip()
    try:
        idx = int(choice) - 1
        if 0 <= idx < len(run_dirs):
            run_dir = run_dirs[idx]
            cmd = ["morphnet", "train", "--resume", str(run_dir)]
            print(f"\nRunning: {' '.join(cmd)}\n")
            import subprocess
            subprocess.run(cmd)
        else:
            print("Invalid choice")
    except ValueError:
        print("Invalid number")
    
    input("\nPress Enter to continue...")


def text_demo():
    """Run demo."""
    print("\nRunning demo...\n")
    import subprocess
    subprocess.run(["morphnet", "demo"])
    input("\nPress Enter to continue...")


def text_champions():
    """View champions."""
    runs_dir = Path("runs")
    if not runs_dir.exists():
        print("No runs found in ./runs/")
        input("Press Enter to continue...")
        return
    
    run_dirs = sorted([d for d in runs_dir.iterdir() if d.is_dir()])
    if not run_dirs:
        print("No runs found in ./runs/")
        input("Press Enter to continue...")
        return
    
    print("\nAvailable runs:")
    for i, d in enumerate(run_dirs, 1):
        print(f"{i}. {d.name}")
    
    choice = input("\nSelect run number: ").strip()
    try:
        idx = int(choice) - 1
        if 0 <= idx < len(run_dirs):
            run_dir = run_dirs[idx]
            cmd = ["morphnet", "champions", "--run", str(run_dir)]
            print(f"\nRunning: {' '.join(cmd)}\n")
            import subprocess
            subprocess.run(cmd)
        else:
            print("Invalid choice")
    except ValueError:
        print("Invalid number")
    
    input("\nPress Enter to continue...")


def text_add_problems():
    """Add problems manually."""
    # First, pick or create a problems file
    problem_files = get_problem_files()
    
    print("\nAvailable problem files:")
    for i, f in enumerate(problem_files, 1):
        print(f"{i}. {f}")
    print(f"{len(problem_files) + 1}. Create new file")
    
    choice = input("\nSelect option: ").strip()
    try:
        idx = int(choice) - 1
        if 0 <= idx < len(problem_files):
            output = problem_files[idx]
        elif idx == len(problem_files):
            output = input("Enter new filename: ").strip() or "problems.jsonl"
        else:
            print("Invalid choice")
            input("Press Enter to continue...")
            return
    except ValueError:
        print("Invalid number")
        input("Press Enter to continue...")
        return
    
    # Check if file exists
    path = Path(output)
    if path.exists():
        print(f"\nFile '{output}' exists. Problems will be appended.")
    else:
        print(f"\nCreating new file '{output}'.")
    
    print("\nEnter input/output pairs. Press Enter on empty input to finish.\n")
    
    count = 0
    with open(output, "a") as f:
        while True:
            inp = input(f"Problem {count+1} input (or Enter to finish): ")
            if not inp:
                break
            
            out = input(f"Problem {count+1} output: ")
            
            import json
            problem = {"id": f"manual-{count+1}", "input": inp, "output": out}
            f.write(json.dumps(problem) + "\n")
            count += 1
            print(f"  Added: '{inp}' → '{out}'\n")
    
    print(f"\nAdded {count} problem(s) to '{output}'.")
    input("Press Enter to continue...")


def text_view_problems():
    """View problems in a dataset."""
    from morphnet.problems import ProblemSet
    
    # First, pick a problems file
    problem_files = get_problem_files()
    
    if not problem_files:
        print("\nNo problem files found in current directory.")
        print("Create one with option 5 (Add problems manually)")
        input("Press Enter to continue...")
        return
    
    print("\nAvailable problem files:")
    for i, f in enumerate(problem_files, 1):
        print(f"{i}. {f}")
    
    choice = input("\nSelect file number: ").strip()
    try:
        idx = int(choice) - 1
        if 0 <= idx < len(problem_files):
            output = problem_files[idx]
        else:
            print("Invalid choice")
            input("Press Enter to continue...")
            return
    except ValueError:
        print("Invalid number")
        input("Press Enter to continue...")
        return
    
    path = Path(output)
    problems = ProblemSet.load(path)
    
    if not problems:
        print(f"\nNo problems in '{output}'")
        input("Press Enter to continue...")
        return
    
    print(f"\nProblems in '{output}' ({len(problems)} total):")
    print(f"{'#':>4} {'id':>12} {'input':>20} {'output':>20}")
    print("-" * 70)
    
    for i, p in enumerate(problems, 1):
        print(f"{i:>4} {p.id:>12} {p.input!r:>20} {p.output!r:>20}")
    
    input("\nPress Enter to continue...")


def text_remove_problems():
    """Remove problems from a dataset."""
    from morphnet.problems import ProblemSet
    
    # First, pick a problems file
    problem_files = get_problem_files()
    
    if not problem_files:
        print("\nNo problem files found in current directory.")
        print("Create one with option 5 (Add problems manually)")
        input("Press Enter to continue...")
        return
    
    print("\nAvailable problem files:")
    for i, f in enumerate(problem_files, 1):
        print(f"{i}. {f}")
    
    choice = input("\nSelect file number: ").strip()
    try:
        idx = int(choice) - 1
        if 0 <= idx < len(problem_files):
            output = problem_files[idx]
        else:
            print("Invalid choice")
            input("Press Enter to continue...")
            return
    except ValueError:
        print("Invalid number")
        input("Press Enter to continue...")
        return
    
    path = Path(output)
    problems = ProblemSet.load(path)
    
    if not problems:
        print(f"\nNo problems in '{output}'")
        input("Press Enter to continue...")
        return
    
    print(f"\nProblems in '{output}' ({len(problems)} total):")
    print(f"{'#':>4} {'id':>12} {'input':>20} {'output':>20}")
    print("-" * 70)
    
    for i, p in enumerate(problems, 1):
        print(f"{i:>4} {p.id:>12} {p.input!r:>20} {p.output!r:>20}")
    
    print("\nEnter numbers to remove (e.g., '3' or '1,4,5'), or 'q' to quit:")
    try:
        selection = input("> ").strip()
        if selection.lower() == 'q':
            return
        
        indices = []
        for part in selection.split(','):
            part = part.strip()
            if part.isdigit():
                idx = int(part) - 1
                if 0 <= idx < len(problems):
                    indices.append(idx)
        
        if not indices:
            print("No valid selections.")
            input("Press Enter to continue...")
            return
        
        # Remove in reverse order to maintain indices
        removed = 0
        for idx in sorted(indices, reverse=True):
            pid = problems[idx].id
            if problems.remove(pid):
                removed += 1
        
        problems.save(path)
        print(f"\nRemoved {removed} problem(s)")
        input("Press Enter to continue...")
        
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.")
        input("Press Enter to continue...")


def shell_main(stdscr) -> int:
    """Main shell loop."""
    curses.curs_set(0)
    curses.start_color()
    curses.use_default_colors()
    
    # Colors
    curses.init_pair(1, curses.COLOR_CYAN, -1)
    curses.init_pair(2, curses.COLOR_BLACK, curses.COLOR_CYAN)
    curses.init_pair(3, curses.COLOR_GREEN, -1)
    
    while True:
        # Show main menu
        choice = show_menu(stdscr, [
            "Train on problems",
            "Resume training",
            "Run demo",
            "View champions",
            "Add problems manually",
            "View problems",
            "Remove problems",
            "Exit"
        ])
        
        if choice is None or choice == 7:  # Exit
            break
        elif choice == 0:  # Train
            train_interactive(stdscr)
        elif choice == 1:  # Resume
            resume_interactive(stdscr)
        elif choice == 2:  # Demo
            run_demo(stdscr)
        elif choice == 3:  # Champions
            view_champions(stdscr)
        elif choice == 4:  # Add problems
            add_problems_manual(stdscr)
        elif choice == 5:  # View problems
            view_problems(stdscr)
        elif choice == 6:  # Remove problems
            remove_problems(stdscr)
    
    return 0


def show_menu(stdscr, options: list[str], title: str = "MorphNet") -> int | None:
    """Show a menu and return the selected index, or None if quit."""
    selected = 0
    
    while True:
        stdscr.clear()
        height, width = stdscr.getmaxyx()
        
        # Title
        stdscr.addstr(1, (width - len(title)) // 2, title, curses.color_pair(1) | curses.A_BOLD)
        
        # Options
        start_y = height // 3
        for i, option in enumerate(options):
            x = (width - len(option) - 4) // 2
            y = start_y + i * 2
            
            if i == selected:
                stdscr.addstr(y, x, f"▶ {option}", curses.color_pair(2) | curses.A_BOLD)
            else:
                stdscr.addstr(y, x + 2, option)
        
        # Footer
        footer = "↑/↓: navigate | Enter: select | q: quit"
        stdscr.addstr(height - 2, (width - len(footer)) // 2, footer, curses.A_DIM)
        
        stdscr.refresh()
        
        key = stdscr.getch()
        
        if key == curses.KEY_UP:
            selected = (selected - 1) % len(options)
        elif key == curses.KEY_DOWN:
            selected = (selected + 1) % len(options)
        elif key == ord('\n') or key == 10:
            return selected
        elif key == ord('q') or key == 27:  # q or ESC
            return None


def prompt_input(stdscr, prompt: str, default: str = "") -> str:
    """Prompt for text input."""
    stdscr.clear()
    height, width = stdscr.getmaxyx()
    
    stdscr.addstr(height // 2, 2, prompt, curses.color_pair(3))
    curses.echo()
    curses.curs_set(1)
    
    try:
        result = stdscr.getstr(height // 2, 2 + len(prompt) + 1, width - 4 - len(prompt)).decode('utf-8')
        return result if result else default
    except:
        return default
    finally:
        curses.noecho()
        curses.curs_set(0)


def train_interactive(stdscr):
    """Interactive training setup."""
    # First, pick a problems file
    problem_files = get_problem_files()
    
    if not problem_files:
        show_message(stdscr, "No problem files found in current directory. Create one with 'Add problems manually'. Press any key...")
        return
    
    choices = [Path(f).name for f in problem_files]
    choice = show_menu(stdscr, choices, "Select problems file")
    
    if choice is None:
        return
    
    problems = problem_files[choice]
    
    # Settings with defaults
    settings = {
        "problems": problems,
        "generations": "100",
        "population": "60",
        "speed": "1.0"
    }
    
    keys = list(settings.keys())
    selected = 0
    editing = None
    edit_buffer = ""
    
    while True:
        stdscr.clear()
        height, width = stdscr.getmaxyx()
        
        # Title
        stdscr.addstr(0, 0, "Training Settings", curses.color_pair(1) | curses.A_BOLD)
        stdscr.addstr(1, 0, "Navigate with ↑/↓, edit with Enter, 's' to start, 'q' to cancel")
        
        # Settings list
        start_y = 3
        for i, key in enumerate(keys):
            y = start_y + i * 2
            label = f"{key:15s} = "
            value = settings[key]
            
            if editing == i:
                # Currently editing this field
                stdscr.addstr(y, 2, f"{key:15s} = ", curses.color_pair(3))
                curses.echo()
                curses.curs_set(1)
                try:
                    new_val = stdscr.getstr(y, 2 + len(f"{key:15s} = "), width - 4 - len(f"{key:15s} = ")).decode('utf-8').strip()
                    if new_val:
                        settings[key] = new_val
                except:
                    pass
                curses.noecho()
                curses.curs_set(0)
                editing = None
            else:
                stdscr.addstr(y, 2, label)
                if i == selected:
                    stdscr.addstr(y, 2 + len(label), value, curses.color_pair(2))
                else:
                    stdscr.addstr(y, 2 + len(label), value)
        
        # Start/Cancel options
        opt_y = start_y + len(keys) * 2 + 2
        options = ["Start training", "Cancel"]
        for i, opt in enumerate(options):
            idx = len(keys) + i
            if idx == selected:
                stdscr.addstr(opt_y + i * 2, 2, f"▶ {opt}", curses.color_pair(2) | curses.A_BOLD)
            else:
                stdscr.addstr(opt_y + i * 2, 4, opt)
        
        stdscr.refresh()
        
        key = stdscr.getch()
        
        if key == curses.KEY_UP:
            selected = max(0, selected - 1)
        elif key == curses.KEY_DOWN:
            selected = min(len(keys) + len(options) - 1, selected + 1)
        elif key == ord('\n') or key == 10:
            if selected < len(keys):
                editing = selected
            elif selected == len(keys):
                # Start training
                break
            elif selected == len(keys) + 1:
                # Cancel
                return
        elif key == ord('s'):
            # Start training
            break
        elif key == ord('q') or key == 27:
            return
    
    # Build command
    cmd = ["morphnet", "train", 
           "--problems", settings["problems"],
           "--generations", settings["generations"],
           "--population", settings["population"],
           "--speed", settings["speed"]]
    
    # Run it
    run_command(stdscr, cmd)


def resume_interactive(stdscr):
    """Interactive resume setup."""
    # List runs
    runs_dir = Path("runs")
    if not runs_dir.exists():
        show_message(stdscr, "No runs found in ./runs/")
        return
    
    run_dirs = sorted([d for d in runs_dir.iterdir() if d.is_dir()])
    if not run_dirs:
        show_message(stdscr, "No runs found in ./runs/")
        return
    
    # Select a run
    choices = [d.name for d in run_dirs]
    choice = show_menu(stdscr, choices, "Select run to resume")
    
    if choice is not None:
        run_dir = run_dirs[choice]
        cmd = ["morphnet", "train", "--resume", str(run_dir)]
        run_command(stdscr, cmd)


def run_demo(stdscr):
    """Run the demo."""
    run_command(stdscr, ["morphnet", "demo"])


def view_champions(stdscr):
    """View champions from a run."""
    # List runs
    runs_dir = Path("runs")
    if not runs_dir.exists():
        show_message(stdscr, "No runs found in ./runs/")
        return
    
    run_dirs = sorted([d for d in runs_dir.iterdir() if d.is_dir()])
    if not run_dirs:
        show_message(stdscr, "No runs found in ./runs/")
        return
    
    # Select a run
    choices = [d.name for d in run_dirs]
    choice = show_menu(stdscr, choices, "Select run to view")
    
    if choice is not None:
        run_dir = run_dirs[choice]
        run_command(stdscr, ["morphnet", "champions", "--run", str(run_dir)])


def add_problems_manual(stdscr):
    """Add problems manually."""
    import json
    
    # First, pick or create a problems file
    problem_files = get_problem_files()
    
    if problem_files:
        choices = [Path(f).name for f in problem_files] + ["Create new file"]
        choice = show_menu(stdscr, choices, "Select problems file")
        
        if choice is None:
            return
        
        if choice < len(problem_files):
            output = problem_files[choice]
            path = Path(output)
            show_message(stdscr, f"'{output}' exists. Problems will be appended. Press any key...")
        else:
            output = prompt_input(stdscr, "Enter new filename:", "problems.jsonl")
            path = Path(output)
            show_message(stdscr, f"Creating '{output}'. Press any key...")
    else:
        output = prompt_input(stdscr, "Enter new filename:", "problems.jsonl")
        path = Path(output)
        show_message(stdscr, f"Creating '{output}'. Press any key...")
    
    count = 0
    with open(output, "a") as f:
        while True:
            stdscr.clear()
            height, width = stdscr.getmaxyx()
            
            stdscr.addstr(0, 0, f"Adding problems to '{output}' (Enter on empty input to finish)", 
                         curses.color_pair(1) | curses.A_BOLD)
            stdscr.addstr(2, 0, f"Problems added: {count}")
            
            prompt = f"Problem {count+1} input: "
            stdscr.addstr(4, 0, prompt, curses.color_pair(3))
            curses.echo()
            curses.curs_set(1)
            
            try:
                inp = stdscr.getstr(4, len(prompt)).decode('utf-8').strip()
            except:
                inp = ""
            
            if not inp:
                curses.noecho()
                curses.curs_set(0)
                break
            
            prompt = f"Problem {count+1} output: "
            stdscr.addstr(6, 0, prompt, curses.color_pair(3))
            
            try:
                out = stdscr.getstr(6, len(prompt)).decode('utf-8').strip()
            except:
                out = ""
            
            curses.noecho()
            curses.curs_set(0)
            
            if not out:
                show_message(stdscr, "Output cannot be empty. Press any key...")
                continue
            
            problem = {"id": f"manual-{count+1}", "input": inp, "output": out}
            f.write(json.dumps(problem) + "\n")
            count += 1
    
    show_message(stdscr, f"Added {count} problem(s) to '{output}'. Press any key...")


def view_problems(stdscr):
    """View problems in a dataset."""
    from morphnet.problems import ProblemSet
    
    # First, pick a problems file
    problem_files = get_problem_files()
    
    if not problem_files:
        show_message(stdscr, "No problem files found in current directory. Create one with 'Add problems manually'. Press any key...")
        return
    
    choices = [Path(f).name for f in problem_files]
    choice = show_menu(stdscr, choices, "Select problems file")
    
    if choice is None:
        return
    
    output = problem_files[choice]
    path = Path(output)
    
    problems = ProblemSet.load(path)
    
    if not problems:
        show_message(stdscr, f"No problems in '{output}'. Press any key...")
        return
    
    # Display problems in a scrollable view
    curses.curs_set(0)
    selected = 0
    offset = 0
    
    while True:
        stdscr.clear()
        height, width = stdscr.getmaxyx()
        
        # Title
        stdscr.addstr(0, 0, f"Problems in '{output}' ({len(problems)} total)", 
                     curses.color_pair(1) | curses.A_BOLD)
        
        # Header
        header = f"{'#':>4} {'id':>12} {'input':>20} {'output':>20}"
        stdscr.addstr(2, 0, header, curses.A_UNDERLINE)
        
        # Problems list
        visible_rows = height - 5
        for i in range(offset, min(offset + visible_rows, len(problems))):
            p = problems[i]
            row = f"{i+1:>4} {p.id:>12} {p.input!r:>20} {p.output!r:>20}"
            y = 3 + (i - offset)
            if i == selected:
                stdscr.addstr(y, 0, row[:width-1], curses.color_pair(2))
            else:
                stdscr.addstr(y, 0, row[:width-1])
        
        # Footer
        footer = "↑/↓: navigate | q: back"
        stdscr.addstr(height - 1, 0, footer[:width-1], curses.A_DIM)
        
        stdscr.refresh()
        
        key = stdscr.getch()
        
        if key == curses.KEY_UP:
            selected = max(0, selected - 1)
            if selected < offset:
                offset = selected
        elif key == curses.KEY_DOWN:
            selected = min(len(problems) - 1, selected + 1)
            if selected >= offset + visible_rows:
                offset = selected - visible_rows + 1
        elif key == ord('q') or key == 27:
            break


def remove_problems(stdscr):
    """Remove problems from a dataset."""
    from morphnet.problems import ProblemSet
    
    # First, pick a problems file
    problem_files = get_problem_files()
    
    if not problem_files:
        show_message(stdscr, "No problem files found in current directory. Create one with 'Add problems manually'. Press any key...")
        return
    
    choices = [Path(f).name for f in problem_files]
    choice = show_menu(stdscr, choices, "Select problems file")
    
    if choice is None:
        return
    
    output = problem_files[choice]
    path = Path(output)
    
    problems = ProblemSet.load(path)
    
    if not problems:
        show_message(stdscr, f"No problems in '{output}'. Press any key...")
        return
    
    # Display problems for selection
    curses.curs_set(0)
    selected = 0
    offset = 0
    marked = set()  # indices of marked problems
    
    while True:
        stdscr.clear()
        height, width = stdscr.getmaxyx()
        
        # Title
        stdscr.addstr(0, 0, f"Remove problems from '{output}' ({len(problems)} total)", 
                     curses.color_pair(1) | curses.A_BOLD)
        
        # Header
        header = f"{'':>4} {'#':>4} {'id':>12} {'input':>20} {'output':>20}"
        stdscr.addstr(2, 0, header, curses.A_UNDERLINE)
        
        # Problems list
        visible_rows = height - 6
        for i in range(offset, min(offset + visible_rows, len(problems))):
            p = problems[i]
            mark = "[X]" if i in marked else "[ ]"
            row = f"{mark:>4} {i+1:>4} {p.id:>12} {p.input!r:>20} {p.output!r:>20}"
            y = 3 + (i - offset)
            if i == selected:
                stdscr.addstr(y, 0, row[:width-1], curses.color_pair(2))
            else:
                stdscr.addstr(y, 0, row[:width-1])
        
        # Footer
        footer = f"Space: mark | d: delete marked | ↑/↓: navigate | q: back ({len(marked)} marked)"
        stdscr.addstr(height - 1, 0, footer[:width-1], curses.A_DIM)
        
        stdscr.refresh()
        
        key = stdscr.getch()
        
        if key == curses.KEY_UP:
            selected = max(0, selected - 1)
            if selected < offset:
                offset = selected
        elif key == curses.KEY_DOWN:
            selected = min(len(problems) - 1, selected + 1)
            if selected >= offset + visible_rows:
                offset = selected - visible_rows + 1
        elif key == ord(' '):  # Space to mark/unmark
            if selected in marked:
                marked.remove(selected)
            else:
                marked.add(selected)
        elif key == ord('d'):  # Delete marked
            if not marked:
                show_message(stdscr, "No problems marked. Use Space to mark. Press any key...")
                continue
            
            # Confirm deletion
            stdscr.clear()
            stdscr.addstr(height // 2, 0, f"Delete {len(marked)} problem(s)? (y/n)", curses.color_pair(1))
            stdscr.refresh()
            confirm = stdscr.getch()
            
            if confirm == ord('y'):
                # Remove marked problems (in reverse order to maintain indices)
                for idx in sorted(marked, reverse=True):
                    pid = problems[idx].id
                    problems.remove(pid)
                
                problems.save(path)
                marked.clear()
                
                # Reload problems
                problems = ProblemSet.load(path)
                if not problems:
                    show_message(stdscr, f"Deleted all problems. File is now empty. Press any key...")
                    break
                selected = 0
                offset = 0
            else:
                show_message(stdscr, "Deletion cancelled. Press any key...")
        elif key == ord('q') or key == 27:
            break


def run_command(stdscr, cmd: list[str]):
    """Run a command and show output."""
    import subprocess
    
    stdscr.clear()
    stdscr.refresh()
    
    # Exit curses temporarily
    curses.endwin()
    
    try:
        # Run the command
        result = subprocess.run(cmd)
        
        # Wait for user
        input("\n\nPress Enter to return to shell...")
    except Exception as e:
        print(f"\nError: {e}")
        input("\nPress Enter to continue...")
    finally:
        # Re-enter curses
        stdscr = curses.initscr()
        curses.start_color()
        curses.use_default_colors()
        curses.init_pair(1, curses.COLOR_CYAN, -1)
        curses.init_pair(2, curses.COLOR_BLACK, curses.COLOR_CYAN)
        curses.init_pair(3, curses.COLOR_GREEN, -1)


def show_message(stdscr, message: str):
    """Show a message and wait for key."""
    stdscr.clear()
    height, width = stdscr.getmaxyx()
    stdscr.addstr(height // 2, (width - len(message)) // 2, message)
    stdscr.refresh()
    stdscr.getch()


def get_problem_files(directory: str = ".") -> list[str]:
    """Get list of problem files in directory."""
    from pathlib import Path
    problem_files = []
    for f in Path(directory).glob("*.jsonl"):
        problem_files.append(str(f))
    return sorted(problem_files)


if __name__ == "__main__":
    sys.exit(launch_shell())
